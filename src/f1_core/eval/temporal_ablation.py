"""Controlled temporal window & recency-weighting ablation (<=2024 CV -> 2025/2026 holdout).

Zero leakage:
- All window selection and recency decay tuning (`lambda in (0.25, 0.45)`) happen strictly
  inside `<=2024` temporal CV folds (`val_2024` or `val_2024_h2`).
- Sealed 2025 (24 races) and 2026 (22 races) holdouts are scored purely for out-of-sample
  verification after selection.
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path
from typing import Any

import numpy as np
from scipy.stats import norm
from sklearn.ensemble import HistGradientBoostingClassifier, HistGradientBoostingRegressor
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits

from f1_core.core.types import RaceData
from f1_core.eval.race_outcome_bench import (
    extract_actual_finish_order,
    load_practice_and_quali_for_race,
)
from f1_core.ingest.fastf1_backfill import (
    DEFAULT_HIST_DIR,
    HistoricalRaceSummary,
    load_historical_results,
)
from f1_core.ingest.loader import load_race
from f1_core.ingest.manifest import discover_cached_races, discover_expanded_train_specs
from f1_core.metrics import brier_score, log_loss_score, multiclass_loss_vectors, summarize_points
from f1_core.models.overtake import (
    OvertakeModelBundle,
    extract_battle_observations,
    fit_loro_circuit_overtake_rates,
    observations_to_matrix,
)
from f1_core.models.pace_bayes import PriorParams, fit_priors
from f1_core.models.pace_hybrid import (
    CausalFeatureStream,
    evaluate_hybrid_pace,
    fit_hybrid_residual_models,
)
from f1_core.models.pit_policy import (
    DRY_COMPOUND_CLASSES,
    PitPolicyBundle,
    _apply_temperature_scaling,
    _filter_dry_pit_rows,
    build_pit_hazard_dataset,
)
from f1_core.models.sc_hazard import fit_loro_circuit_sc_rates
from f1_core.models.sc_timing import _build_lap_targets, fit_sc_timing_bundle
from f1_core.models.survival_cliff import extract_cliff_risk_dataset, fit_and_benchmark_tyre_cliff

DEFAULT_DATA_DIR = Path(__file__).resolve().parents[3] / "data"
DEFAULT_OUT_PATH = Path(__file__).resolve().parents[3] / "outputs" / "eval_temporal_ablation.json"
RECOVERED_2023_KEYS: frozenset[int] = frozenset({7779, 7787, 7953, 9070, 9078, 9094})


def _make_recency_weights(
    races: list[RaceData],
    decay_lambda: float,
    max_year: int | None = None,
) -> dict[int, float]:
    ref_year = max((r.spec.year for r in races), default=2024) if max_year is None else max_year
    return {
        r.spec.session_key: math.exp(-decay_lambda * max(0, ref_year - r.spec.year)) for r in races
    }


def _eval_openf1_models(
    train_races: list[RaceData],
    eval_races: list[RaceData],
    data_dir: Path,
    race_weights: dict[int, float] | None = None,
) -> dict[str, dict[str, float]]:
    priors = fit_priors(train_races)

    # 1. Pace (M1 / ML-1)
    hyb = fit_hybrid_residual_models(train_races, priors, race_weights=race_weights)
    hyb_res, _, _ = evaluate_hybrid_pace(eval_races, priors, hyb)
    h1_sum = summarize_points([p for p in hyb_res["Hybrid_ML_OnlineACI"] if p.horizon == 1])
    h5_sum = summarize_points([p for p in hyb_res["Hybrid_ML_OnlineACI"] if p.horizon == 5])

    # 2. Pit Trigger (ML-2A) & Next Compound (ML-2B)
    pit_b = PitPolicyBundle.fit_from_races(
        train_races, priors, data_dir=data_dir, race_weights=race_weights
    )
    eval_pit_rows = build_pit_hazard_dataset(eval_races, priors, data_dir=data_dir)
    x_pit = np.vstack([r.full_x for r in eval_pit_rows])
    y_pit = np.array([r.y_pits_next_lap for r in eval_pit_rows], dtype=int)
    p_pit = pit_b.predict_pit_proba_full(x_pit)

    dry_pits = _filter_dry_pit_rows(eval_pit_rows)
    x_cm = np.vstack([r.compound_x for r in dry_pits])
    comp_map: dict[str, int] = {c: idx for idx, c in enumerate(DRY_COMPOUND_CLASSES)}
    y_cm = np.array([comp_map[str(r.next_compound)] for r in dry_pits], dtype=int)
    raw_cm = pit_b.compound_model.predict_proba(x_cm)
    p_cm = _apply_temperature_scaling(raw_cm, pit_b.compound_temperature)
    cm_ll, _ = multiclass_loss_vectors(y_cm, p_cm)

    # 3. Overtake (ML-3A) & Traffic Delay (DB0)
    ov_b = OvertakeModelBundle.fit_from_races(train_races, priors, race_weights=race_weights)
    eval_obs = extract_battle_observations(
        eval_races, priors, ov_b.circuit_pass_rates, ov_b.global_pass_rate
    )
    x_ov = observations_to_matrix(eval_obs)
    y_ov = np.array([o.overtook for o in eval_obs], dtype=int)
    p_ov = ov_b.predict_pass_proba_ml(x_ov)
    blk_mask = y_ov == 0
    y_delay = np.array([o.attacker_delay_s for o in eval_obs if o.overtook == 0], dtype=float)
    pred_delay = ov_b.predict_delay_baseline(x_ov[blk_mask])

    # 4. Tyre Cliff Survival (ML-5)
    cliff_b, cliff_rep = fit_and_benchmark_tyre_cliff(
        train_races, eval_races, eval_races, priors, race_weights=race_weights
    )
    _ = cliff_b

    # 5. SC Timing (ML-8 SC-HAWKES)
    sc_b = fit_sc_timing_bundle(train_races, race_weights=race_weights)
    sc_rows = _build_lap_targets(eval_races, sc_b.circuit_sc_rates, sc_b.global_lap_rate)
    p_sc_exact: list[float] = []
    for r in sc_rows:
        z = sc_b.intercept
        for i in range(len(sc_b.coef)):
            sc = sc_b.scaler_scale[i] if sc_b.scaler_scale[i] > 1e-9 else 1.0
            z += sc_b.coef[i] * ((float(r.x[i]) - sc_b.scaler_mean[i]) / sc)
        p_sc_exact.append(max(0.001, min(0.65, 1.0 / (1.0 + math.exp(-max(-20.0, min(20.0, z)))))))
    y_sc = np.array([r.y_sc_this_lap for r in sc_rows], dtype=float)

    return {
        "pace_ml1": {
            "h1_mae": round(float(h1_sum.get("mae", 0.0)), 4),
            "h1_crps": round(float(h1_sum.get("crps", 0.0)), 4),
            "h5_mae": round(float(h5_sum.get("mae", 0.0)), 4),
            "h5_crps": round(float(h5_sum.get("crps", 0.0)), 4),
        },
        "pit_ml2a": {
            "logloss": round(log_loss_score(y_pit.astype(float), p_pit), 5),
            "brier": round(brier_score(y_pit.astype(float), p_pit), 5),
            "pr_auc": round(float(average_precision_score(y_pit, p_pit)), 4),
        },
        "comp_ml2b": {
            "logloss": round(float(np.mean(cm_ll)), 4),
            "top1_acc": round(float(np.mean(np.argmax(p_cm, axis=1) == y_cm)), 4),
        },
        "overtake_ml3a": {
            "logloss": round(log_loss_score(y_ov.astype(float), p_ov), 4),
            "roc_auc": round(float(roc_auc_score(y_ov, p_ov)), 4),
            "delay_db0_mae": round(float(np.mean(np.abs(y_delay - pred_delay))), 4),
        },
        "cliff_ml5": {
            "logloss": cliff_rep.metrics_2025.gbdt_logloss,
            "pr_auc": cliff_rep.metrics_2025.gbdt_pr_auc,
        },
        "sc_ml8": {
            "lap_logloss": round(log_loss_score(y_sc, np.asarray(p_sc_exact, dtype=float)), 5),
        },
    }


def _is_race_dnf(row_cat: str, status: str) -> bool:
    return row_cat != "FINISHED" and status.strip().lower() not in ("did not start", "withdrew")


def _eval_historical_outcomes(
    train_hist: list[HistoricalRaceSummary],
    eval_hist: list[HistoricalRaceSummary] | None,
    eval_openf1: list[RaceData] | None,
    data_dir: Path,
    decay_lambda: float | None = None,
) -> dict[str, dict[str, float]]:
    """Ablate 2018-2024 windows on DNF hazard and Pre-Race Grid->Finish Win/Podium models."""
    max_yr = max(r.year for r in train_hist)
    # Build shrunk team & circuit DNF rates strictly from train_hist
    team_tot: dict[str, float] = {}
    team_dnf: dict[str, float] = {}
    circ_tot: dict[str, float] = {}
    circ_dnf: dict[str, float] = {}
    tot_w = 0.0
    dnf_w = 0.0
    for r in train_hist:
        w = math.exp(-decay_lambda * max(0, max_yr - r.year)) if decay_lambda is not None else 1.0
        for row in r.results:
            is_dnf = 1.0 if _is_race_dnf(row.dnf_category, row.status) else 0.0
            team_tot[row.team_name] = team_tot.get(row.team_name, 0.0) + w
            team_dnf[row.team_name] = team_dnf.get(row.team_name, 0.0) + w * is_dnf
            circ_tot[r.circuit] = circ_tot.get(r.circuit, 0.0) + w
            circ_dnf[r.circuit] = circ_dnf.get(r.circuit, 0.0) + w * is_dnf
            tot_w += w
            dnf_w += w * is_dnf
    global_dnf = dnf_w / max(tot_w, 1.0)

    def _dnf_feats(grid_pos: int, team: str, circuit: str) -> list[float]:
        gp = float(grid_pos if grid_pos > 0 else 20)
        t_rate = (team_dnf.get(team, 0.0) + 15.0 * global_dnf) / (team_tot.get(team, 0.0) + 15.0)
        c_rate = (circ_dnf.get(circuit, 0.0) + 20.0 * global_dnf) / (
            circ_tot.get(circuit, 0.0) + 20.0
        )
        return [gp, t_rate, c_rate]

    def _grid_feats(grid_pos: int, team: str) -> list[float]:
        gp = float(grid_pos if grid_pos > 0 else 20)
        return [gp, 1.0 if gp == 1.0 else 0.0, 1.0 if gp <= 3.0 else 0.0]

    x_dnf_tr: list[list[float]] = []
    y_dnf_tr: list[int] = []
    x_grd_tr: list[list[float]] = []
    y_win_tr: list[int] = []
    y_pod_tr: list[int] = []
    w_tr: list[float] = []

    for r in train_hist:
        w = math.exp(-decay_lambda * max(0, max_yr - r.year)) if decay_lambda is not None else 1.0
        for row in r.results:
            x_dnf_tr.append(_dnf_feats(row.grid_position, row.team_name, r.circuit))
            y_dnf_tr.append(1 if _is_race_dnf(row.dnf_category, row.status) else 0)
            x_grd_tr.append(_grid_feats(row.grid_position, row.team_name))
            y_win_tr.append(1 if row.position == 1 else 0)
            y_pod_tr.append(1 if row.position <= 3 else 0)
            w_tr.append(w)

    w_arr = np.asarray(w_tr, dtype=float)
    dnf_pipe = Pipeline([("s", StandardScaler()), ("c", LogisticRegression(C=0.5, max_iter=500))])
    dnf_pipe.fit(np.asarray(x_dnf_tr), np.asarray(y_dnf_tr), c__sample_weight=w_arr)

    win_pipe = Pipeline([("s", StandardScaler()), ("c", LogisticRegression(C=0.5, max_iter=500))])
    win_pipe.fit(np.asarray(x_grd_tr), np.asarray(y_win_tr), c__sample_weight=w_arr)

    pod_pipe = Pipeline([("s", StandardScaler()), ("c", LogisticRegression(C=0.5, max_iter=500))])
    pod_pipe.fit(np.asarray(x_grd_tr), np.asarray(y_pod_tr), c__sample_weight=w_arr)

    # Evaluate on either HistoricalRaceSummary (e.g. val_2024) or OpenF1 races (2025/2026)
    dnf_y: list[float] = []
    dnf_p: list[float] = []
    win_lls: list[float] = []
    pod_y: list[float] = []
    pod_p: list[float] = []

    if eval_hist is not None:
        for r in eval_hist:
            xd = np.asarray(
                [_dnf_feats(row.grid_position, row.team_name, r.circuit) for row in r.results]
            )
            xg = np.asarray([_grid_feats(row.grid_position, row.team_name) for row in r.results])
            pd_vals = dnf_pipe.predict_proba(xd)[:, 1]
            pw_vals = win_pipe.predict_proba(xg)[:, 1]
            pw_norm = pw_vals / max(float(np.sum(pw_vals)), 1e-9)
            pp_vals = pod_pipe.predict_proba(xg)[:, 1]
            for idx, row in enumerate(r.results):
                dnf_y.append(1.0 if _is_race_dnf(row.dnf_category, row.status) else 0.0)
                dnf_p.append(float(pd_vals[idx]))
                pod_y.append(1.0 if row.position <= 3 else 0.0)
                pod_p.append(float(pp_vals[idx]))
                if row.position == 1:
                    win_lls.append(float(-math.log(max(float(pw_norm[idx]), 1e-6))))
    elif eval_openf1 is not None:
        for r in eval_openf1:
            actual_order = extract_actual_finish_order(r, data_dir)
            if len(actual_order) < 6:
                continue
            try:
                prac, quali, _ = load_practice_and_quali_for_race(r, data_dir)
            except (FileNotFoundError, ValueError):
                continue
            if quali is not None and len(quali.cutoffs.standings) >= 10:
                grid_list = [
                    (s.position, s.driver_number, s.team_name) for s in quali.cutoffs.standings[:20]
                ]
            else:
                grid_list = [
                    (s.position, s.driver_number, s.team_name) for s in prac.standings[:20]
                ]
            laps_by_drv: dict[int, int] = {}
            for lp in r.laps:
                laps_by_drv[lp.driver_number] = max(
                    laps_by_drv.get(lp.driver_number, 0), lp.lap_number
                )

            xd = np.asarray([_dnf_feats(gp, team, r.circuit) for gp, _, team in grid_list])
            xg = np.asarray([_grid_feats(gp, team) for gp, _, team in grid_list])
            pd_vals = dnf_pipe.predict_proba(xd)[:, 1]
            pw_vals = win_pipe.predict_proba(xg)[:, 1]
            pw_norm = pw_vals / max(float(np.sum(pw_vals)), 1e-9)
            pp_vals = pod_pipe.predict_proba(xg)[:, 1]
            for idx, (_gp, dn, _team) in enumerate(grid_list):
                fin = actual_order.get(dn, 20)
                is_dnf = 1.0 if laps_by_drv.get(dn, 0) < int(0.88 * r.total_laps) else 0.0
                dnf_y.append(is_dnf)
                dnf_p.append(float(pd_vals[idx]))
                pod_y.append(1.0 if fin <= 3 else 0.0)
                pod_p.append(float(pp_vals[idx]))
                if fin == 1:
                    win_lls.append(float(-math.log(max(float(pw_norm[idx]), 1e-6))))

    return {
        "dnf_hazard": {
            "logloss": round(log_loss_score(np.asarray(dnf_y), np.asarray(dnf_p)), 5),
            "brier": round(brier_score(np.asarray(dnf_y), np.asarray(dnf_p)), 5),
        },
        "grid_outcome": {
            "winner_logloss": round(float(np.mean(win_lls)) if win_lls else 0.0, 4),
            "podium_brier": round(brier_score(np.asarray(pod_y), np.asarray(pod_p)), 5),
        },
    }


def run_temporal_ablation(
    *,
    data_dir: Path = DEFAULT_DATA_DIR,
    hist_dir: Path = DEFAULT_HIST_DIR,
) -> dict[str, object]:
    """Run strictly causal <=2024 CV temporal ablation and verify winners on 2025 & 2026."""
    specs = discover_cached_races(data_dir, require_pits=True)
    all_races = [load_race(s, data_dir) for s in specs]

    r_2023_all = [r for r in all_races if r.spec.year == 2023]
    r_2023_orig = [r for r in r_2023_all if r.spec.session_key not in RECOVERED_2023_KEYS]
    r_2024 = [r for r in all_races if r.spec.year == 2024]
    r_2024_h1 = r_2024[:12]
    r_2024_h2 = r_2024[12:]
    r_2025 = [r for r in all_races if r.spec.split == "holdout_2025"]
    r_2026 = [r for r in all_races if r.spec.split == "reg_shift_2026"]

    # Part A1: Effect of recovering the 6 skipped 2023 races (train 2023 -> val 2024)
    cv_2023_orig = _eval_openf1_models(r_2023_orig, r_2024, data_dir)
    cv_2023_rec = _eval_openf1_models(r_2023_all, r_2024, data_dir)

    # Part A2: OpenF1 training window & recency ablation on <=2024 CV (val = 2024_H2)
    cv_windows_openf1 = {
        "orig_40_subset": _eval_openf1_models(r_2023_orig + r_2024_h1, r_2024_h2, data_dir),
        "rec_unweighted": _eval_openf1_models(r_2023_all + r_2024_h1, r_2024_h2, data_dir),
        "recent_2024_only": _eval_openf1_models(r_2024_h1, r_2024_h2, data_dir),
        "recency_lam025": _eval_openf1_models(
            r_2023_all + r_2024_h1,
            r_2024_h2,
            data_dir,
            race_weights=_make_recency_weights(r_2023_all + r_2024_h1, 0.25, max_year=2024),
        ),
        "recency_lam045": _eval_openf1_models(
            r_2023_all + r_2024_h1,
            r_2024_h2,
            data_dir,
            race_weights=_make_recency_weights(r_2023_all + r_2024_h1, 0.45, max_year=2024),
        ),
    }

    # Select winning OpenF1 window per family strictly on val_2024_h2 primary proper score
    family_metric_key = {
        "pace_ml1": ("h5_crps", True),
        "pit_ml2a": ("logloss", True),
        "comp_ml2b": ("logloss", True),
        "overtake_ml3a": ("logloss", True),
        "cliff_ml5": ("logloss", True),
        "sc_ml8": ("lap_logloss", True),
    }
    openf1_winners: dict[str, str] = {}
    for fam, (m_key, lower_is_better) in family_metric_key.items():
        best_w = min(
            cv_windows_openf1,
            key=lambda w_name: (
                cv_windows_openf1[w_name][fam][m_key]
                if lower_is_better
                else -cv_windows_openf1[w_name][fam][m_key]
            ),
        )
        openf1_winners[fam] = best_w

    # Verify full <=2024 windows on sealed 2025 & 2026 holdouts
    full_train_configs: dict[str, tuple[list[RaceData], dict[int, float] | None]] = {
        "orig_40_subset": (r_2023_orig + r_2024, None),
        "rec_unweighted": (r_2023_all + r_2024, None),
        "recent_2024_only": (r_2024, None),
        "recency_lam025": (
            r_2023_all + r_2024,
            _make_recency_weights(r_2023_all + r_2024, 0.25, max_year=2024),
        ),
        "recency_lam045": (
            r_2023_all + r_2024,
            _make_recency_weights(r_2023_all + r_2024, 0.45, max_year=2024),
        ),
    }
    openf1_holdout_2025: dict[str, dict[str, dict[str, float]]] = {}
    openf1_holdout_2026: dict[str, dict[str, dict[str, float]]] = {}
    for w_name, (tr_list, rw) in full_train_configs.items():
        openf1_holdout_2025[w_name] = _eval_openf1_models(tr_list, r_2025, data_dir, rw)
        openf1_holdout_2026[w_name] = _eval_openf1_models(tr_list, r_2026, data_dir, rw)

    # Part B: Historical 2018-2024 Jolpica ablation (CV val = 2024, then 2025/2026 verification)
    hist_all = load_historical_results(hist_dir)
    hist_val_2024 = [r for r in hist_all if r.year == 2024]
    hist_le_2023 = [r for r in hist_all if r.year <= 2023]
    hist_le_2024 = [r for r in hist_all if r.year <= 2024]

    cv_windows_hist = {
        "era_2023_2024": _eval_historical_outcomes(
            [r for r in hist_le_2023 if r.year == 2023], hist_val_2024, None, data_dir, None
        ),
        "ground_effect_2022_2024": _eval_historical_outcomes(
            [r for r in hist_le_2023 if r.year >= 2022], hist_val_2024, None, data_dir, None
        ),
        "all_2018_2024_unweighted": _eval_historical_outcomes(
            hist_le_2023, hist_val_2024, None, data_dir, None
        ),
        "all_2018_2024_recency_lam025": _eval_historical_outcomes(
            hist_le_2023, hist_val_2024, None, data_dir, 0.25
        ),
        "all_2018_2024_recency_lam045": _eval_historical_outcomes(
            hist_le_2023, hist_val_2024, None, data_dir, 0.45
        ),
    }

    hist_winners = {
        "dnf_hazard": min(
            cv_windows_hist, key=lambda w: cv_windows_hist[w]["dnf_hazard"]["logloss"]
        ),
        "grid_outcome": min(
            cv_windows_hist, key=lambda w: cv_windows_hist[w]["grid_outcome"]["winner_logloss"]
        ),
    }

    hist_full_specs: dict[str, tuple[list[HistoricalRaceSummary], float | None]] = {
        "era_2023_2024": ([r for r in hist_le_2024 if r.year >= 2023], None),
        "ground_effect_2022_2024": ([r for r in hist_le_2024 if r.year >= 2022], None),
        "all_2018_2024_unweighted": (hist_le_2024, None),
        "all_2018_2024_recency_lam025": (hist_le_2024, 0.25),
        "all_2018_2024_recency_lam045": (hist_le_2024, 0.45),
    }
    hist_holdout_2025: dict[str, dict[str, dict[str, float]]] = {}
    hist_holdout_2026: dict[str, dict[str, dict[str, float]]] = {}
    for w_name, (tr_h, lam) in hist_full_specs.items():
        hist_holdout_2025[w_name] = _eval_historical_outcomes(tr_h, None, r_2025, data_dir, lam)
        hist_holdout_2026[w_name] = _eval_historical_outcomes(tr_h, None, r_2026, data_dir, lam)

    return {
        "schema_version": "1.0.0",
        "part_a_openf1_2023_recovery_val2024": {
            "orig_16": cv_2023_orig,
            "recovered_22": cv_2023_rec,
        },
        "part_a_openf1_cv_val2024_h2": cv_windows_openf1,
        "part_a_openf1_cv_winners": openf1_winners,
        "part_a_openf1_holdout_2025": openf1_holdout_2025,
        "part_a_openf1_holdout_2026": openf1_holdout_2026,
        "part_b_hist_cv_val2024": cv_windows_hist,
        "part_b_hist_cv_winners": hist_winners,
        "part_b_hist_holdout_2025": hist_holdout_2025,
        "part_b_hist_holdout_2026": hist_holdout_2026,
    }


def _extract_pace_h5_arrays(
    races: list[RaceData],
    priors: PriorParams,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    xs: list[np.ndarray] = []
    ys: list[float] = []
    m1_sds: list[float] = []
    years: list[int] = []
    for race in races:
        stream = CausalFeatureStream(priors)
        stream.reset(race.circuit, race.total_laps)
        by_dl = {(lp.driver_number, lp.lap_number): lp for lp in race.laps}
        for lp in race.laps:
            stream.observe(lp)
            if not lp.is_clean:
                continue
            fut = by_dl.get((lp.driver_number, lp.lap_number + 5))
            if fut is None or not fut.is_clean or fut.stint_number != lp.stint_number:
                continue
            if any(
                (mid := by_dl.get((lp.driver_number, lp.lap_number + k))) is not None
                and mid.is_neutralized
                for k in range(1, 6)
            ):
                continue
            built = stream.build_features(lp, 5)
            if built is None:
                continue
            vec, m1_mean, m1_sd = built
            xs.append(vec)
            ys.append(float(np.clip(fut.lap_duration - m1_mean, -4.5, 4.5)))
            m1_sds.append(float(m1_sd))
            years.append(race.spec.year)
    return (
        np.vstack(xs),
        np.asarray(ys, dtype=float),
        np.asarray(m1_sds, dtype=float),
        np.asarray(years, dtype=int),
    )


def _extract_all_cached(
    races: list[RaceData],
    priors: PriorParams,
    data_dir: Path,
) -> dict[str, Any]:
    """Extract all 6 task feature arrays once with per-row race years."""
    xp, yp, m1sd_p, yr_p = _extract_pace_h5_arrays(races, priors)

    pit_rows = build_pit_hazard_dataset(races, priors, data_dir=data_dir)
    yr_by_lbl = {f"{r.spec.year}_{r.spec.circuit}": r.spec.year for r in races}
    x_pit = np.vstack([r.full_x for r in pit_rows])
    y_pit = np.array([r.y_pits_next_lap for r in pit_rows], dtype=int)
    yr_pit = np.array([yr_by_lbl[r.race_label] for r in pit_rows], dtype=int)

    comp_map: dict[str, int] = {c: idx for idx, c in enumerate(DRY_COMPOUND_CLASSES)}
    dry_pits = _filter_dry_pit_rows(pit_rows)
    x_cm = np.vstack([r.compound_x for r in dry_pits])
    y_cm = np.array([comp_map[str(r.next_compound)] for r in dry_pits], dtype=int)
    yr_cm = np.array([yr_by_lbl[r.race_label] for r in dry_pits], dtype=int)

    # Use uniform rate prior when extracting battles, updated per window inside evaluation
    obs = extract_battle_observations(races, priors, {}, 0.08)
    x_ov = observations_to_matrix(obs)
    y_ov = np.array([o.overtook for o in obs], dtype=int)
    y_del = np.array([o.attacker_delay_s for o in obs], dtype=float)
    yr_ov = np.array([yr_by_lbl[o.race_label] for o in obs], dtype=int)
    sk_ov = [o.circuit for o in obs]

    xcl_parts: list[np.ndarray] = []
    ycl_parts: list[np.ndarray] = []
    yrcl_parts: list[np.ndarray] = []
    for r in races:
        xr, yr_arr, _ = extract_cliff_risk_dataset([r], priors)
        if len(yr_arr):
            xcl_parts.append(xr)
            ycl_parts.append(yr_arr)
            yrcl_parts.append(np.full(len(yr_arr), r.spec.year, dtype=int))
    x_cl = np.vstack(xcl_parts)
    y_cl = np.concatenate(ycl_parts)
    yr_cl = np.concatenate(yrcl_parts)

    sc_rows = _build_lap_targets(races, {}, 0.025)
    x_sc = np.vstack([r.x for r in sc_rows])
    y_sc = np.array([r.y_sc_this_lap for r in sc_rows], dtype=int)
    yr_sc = np.array([yr_by_lbl[r.race_label] for r in sc_rows], dtype=int)
    circ_sc = [r.race_label.split("_", 1)[1] for r in sc_rows]

    return {
        "races": races,
        "xp": xp,
        "yp": yp,
        "m1sd_p": m1sd_p,
        "yr_p": yr_p,
        "x_pit": x_pit,
        "y_pit": y_pit,
        "yr_pit": yr_pit,
        "x_cm": x_cm,
        "y_cm": y_cm,
        "yr_cm": yr_cm,
        "x_ov": x_ov,
        "y_ov": y_ov,
        "y_del": y_del,
        "yr_ov": yr_ov,
        "circ_ov": sk_ov,
        "x_cl": x_cl,
        "y_cl": y_cl,
        "yr_cl": yr_cl,
        "x_sc": x_sc,
        "y_sc": y_sc,
        "yr_sc": yr_sc,
        "circ_sc": circ_sc,
    }


def _eval_cached_window(
    tr_cache: dict[str, Any],
    ev_cache: dict[str, Any],
    min_year: int,
    decay_lambda: float | None,
    max_year: int,
) -> dict[str, dict[str, float]]:
    tr_races: list[RaceData] = [r for r in tr_cache["races"] if r.spec.year >= min_year]

    def _w(yr_arr: np.ndarray) -> tuple[np.ndarray, np.ndarray | None]:
        m = yr_arr >= min_year
        if decay_lambda is None:
            return m, None
        return m, np.exp(-decay_lambda * np.maximum(0, max_year - yr_arr[m]))

    with threadpool_limits(limits=1):
        # 1. Pace ML-1 H5
        xp, yp = np.asarray(tr_cache["xp"]), np.asarray(tr_cache["yp"])
        yr_p = np.asarray(tr_cache["yr_p"])
        mp, wp = _w(yr_p)
        reg = HistGradientBoostingRegressor(
            loss="squared_error",
            max_depth=4,
            min_samples_leaf=40,
            learning_rate=0.04,
            max_iter=120,
            l2_regularization=4.0,
            random_state=47,
        )
        reg.fit(xp[mp], yp[mp], sample_weight=wp)
        tr_sd = float(np.clip(np.std(yp[mp] - reg.predict(xp[mp])), 0.25, 2.5))
        xp_ev, yp_ev = np.asarray(ev_cache["xp"]), np.asarray(ev_cache["yp"])
        m1sd_ev = np.asarray(ev_cache["m1sd_p"])
        pred_ev = reg.predict(xp_ev)
        eff_sd = np.maximum(0.25, np.sqrt(m1sd_ev**2 + tr_sd**2) * 0.72)
        h5_crps = float(
            np.mean(
                [
                    s
                    * (
                        ((y - mu) / s) * (2.0 * norm.cdf((y - mu) / s) - 1.0)
                        + 2.0 * norm.pdf((y - mu) / s)
                        - 1.0 / math.sqrt(math.pi)
                    )
                    for y, mu, s in zip(yp_ev, pred_ev, eff_sd, strict=True)
                ]
            )
        )
        h5_mae = float(np.mean(np.abs(yp_ev - pred_ev)))

        # 2. Pit Trigger ML-2A
        xpit, ypit = np.asarray(tr_cache["x_pit"]), np.asarray(tr_cache["y_pit"])
        mpit, wpit = _w(np.asarray(tr_cache["yr_pit"]))
        clf_pit = HistGradientBoostingClassifier(
            max_depth=4,
            min_samples_leaf=50,
            learning_rate=0.04,
            max_iter=120,
            l2_regularization=3.0,
            random_state=42,
        )
        clf_pit.fit(xpit[mpit], ypit[mpit], sample_weight=wpit)
        p_pit = clf_pit.predict_proba(np.asarray(ev_cache["x_pit"]))[:, 1]
        y_pit_ev = np.asarray(ev_cache["y_pit"], dtype=int)

        # 3. Compound ML-2B
        xcm, ycm = np.asarray(tr_cache["x_cm"]), np.asarray(tr_cache["y_cm"])
        mcm, wcm = _w(np.asarray(tr_cache["yr_cm"]))
        clf_cm = HistGradientBoostingClassifier(
            max_depth=3,
            min_samples_leaf=20,
            learning_rate=0.04,
            max_iter=100,
            l2_regularization=4.0,
            random_state=42,
        )
        clf_cm.fit(xcm[mcm], ycm[mcm], sample_weight=wcm)
        p_cm = np.asarray(clf_cm.predict_proba(np.asarray(ev_cache["x_cm"])), dtype=float)
        y_cm_ev = np.asarray(ev_cache["y_cm"], dtype=int)
        cm_ll, _ = multiclass_loss_vectors(y_cm_ev, p_cm)

        # 4. Overtake ML-3A & DB0
        _, full_ov, glob_ov = fit_loro_circuit_overtake_rates(tr_races)
        xov_tr_all = np.asarray(tr_cache["x_ov"]).copy()
        cov_tr = [str(c) for c in tr_cache["circ_ov"]]
        xov_tr_all[:, 8] = [full_ov.get(c, glob_ov) for c in cov_tr]
        mov, wov = _w(np.asarray(tr_cache["yr_ov"]))
        yov_tr = np.asarray(tr_cache["y_ov"])
        clf_ov = HistGradientBoostingClassifier(
            max_depth=3,
            min_samples_leaf=40,
            learning_rate=0.03,
            max_iter=120,
            l2_regularization=5.0,
            random_state=42,
        )
        clf_ov.fit(xov_tr_all[mov], yov_tr[mov], sample_weight=wov)
        xov_ev = np.asarray(ev_cache["x_ov"]).copy()
        cov_ev = [str(c) for c in ev_cache["circ_ov"]]
        xov_ev[:, 8] = [full_ov.get(c, glob_ov) for c in cov_ev]
        y_ov_ev = np.asarray(ev_cache["y_ov"], dtype=int)
        p_ov = clf_ov.predict_proba(xov_ev)[:, 1]
        # DB0 delay ridge on blocked rows
        blk_tr = mov & (yov_tr == 0)
        w_blk = (
            None
            if decay_lambda is None
            else np.exp(
                -decay_lambda * np.maximum(0, max_year - np.asarray(tr_cache["yr_ov"])[blk_tr])
            )
        )
        db0 = Pipeline([("s", StandardScaler()), ("r", Ridge(alpha=10.0))])
        db0.fit(
            xov_tr_all[blk_tr, :2],
            np.clip(np.asarray(tr_cache["y_del"])[blk_tr], -3.0, 6.0),
            r__sample_weight=w_blk,
        )
        blk_ev = y_ov_ev == 0
        pred_del = db0.predict(xov_ev[blk_ev, :2])
        y_del_ev = np.asarray(ev_cache["y_del"])[blk_ev]

        # 5. Cliff ML-5
        xcl, ycl = np.asarray(tr_cache["x_cl"]), np.asarray(tr_cache["y_cl"])
        mcl, wcl = _w(np.asarray(tr_cache["yr_cl"]))
        clf_cl = HistGradientBoostingClassifier(
            max_depth=4,
            min_samples_leaf=40,
            learning_rate=0.04,
            max_iter=120,
            l2_regularization=4.0,
            random_state=42,
        )
        clf_cl.fit(xcl[mcl], ycl[mcl], sample_weight=wcl)
        p_cl = clf_cl.predict_proba(np.asarray(ev_cache["x_cl"]))[:, 1]
        y_cl_ev = np.asarray(ev_cache["y_cl"], dtype=int)

        # 6. SC-HAWKES ML-8
        _, full_sc, glob_sc = fit_loro_circuit_sc_rates(tr_races, shrink_k=150.0)
        xsc_tr_all = np.asarray(tr_cache["x_sc"]).copy()
        csc_tr = [str(c) for c in tr_cache["circ_sc"]]
        xsc_tr_all[:, 4] = [full_sc.get(c, glob_sc) for c in csc_tr]
        msc, wsc = _w(np.asarray(tr_cache["yr_sc"]))
        ysc_tr = np.asarray(tr_cache["y_sc"])
        clf_sc = Pipeline(
            [("s", StandardScaler()), ("c", LogisticRegression(C=0.20, max_iter=400))]
        )
        clf_sc.fit(xsc_tr_all[msc], ysc_tr[msc], c__sample_weight=wsc)
        xsc_ev = np.asarray(ev_cache["x_sc"]).copy()
        csc_ev = [str(c) for c in ev_cache["circ_sc"]]
        xsc_ev[:, 4] = [full_sc.get(c, glob_sc) for c in csc_ev]
        y_sc_ev = np.asarray(ev_cache["y_sc"], dtype=float)
        p_sc = np.clip(clf_sc.predict_proba(xsc_ev)[:, 1], 0.001, 0.65)

    return {
        "pace_ml1": {
            "h5_mae": round(h5_mae, 4),
            "h5_crps": round(h5_crps, 4),
        },
        "pit_ml2a": {
            "logloss": round(log_loss_score(y_pit_ev.astype(float), p_pit), 5),
            "brier": round(brier_score(y_pit_ev.astype(float), p_pit), 5),
            "pr_auc": round(float(average_precision_score(y_pit_ev, p_pit)), 4),
        },
        "comp_ml2b": {
            "logloss": round(float(np.mean(cm_ll)), 4),
            "top1_acc": round(float(np.mean(np.argmax(p_cm, axis=1) == y_cm_ev)), 4),
        },
        "overtake_ml3a": {
            "logloss": round(log_loss_score(y_ov_ev.astype(float), p_ov), 4),
            "roc_auc": round(float(roc_auc_score(y_ov_ev, p_ov)), 4),
            "delay_db0_mae": round(float(np.mean(np.abs(y_del_ev - pred_del))), 4),
        },
        "cliff_ml5": {
            "logloss": round(log_loss_score(y_cl_ev.astype(float), p_cl), 5),
            "pr_auc": round(float(average_precision_score(y_cl_ev, p_cl)), 4),
        },
        "sc_ml8": {
            "lap_logloss": round(log_loss_score(y_sc_ev, p_sc), 5),
        },
    }


def run_expanded_temporal_ablation(
    *,
    data_dir: Path = DEFAULT_DATA_DIR,
) -> dict[str, object]:
    """Compare 2018-2024 lap windows strictly on val_2024 CV, then score 2025/2026."""
    openf1_specs = discover_cached_races(data_dir, require_pits=True)
    openf1_races = [load_race(s, data_dir) for s in openf1_specs]
    exp_specs = discover_expanded_train_specs(data_dir, min_year=2018, max_year=2024)
    exp_races = [load_race(s, data_dir) for s in exp_specs]

    tr_le_2023 = [r for r in exp_races if r.spec.year <= 2023]
    val_2024 = [r for r in exp_races if r.spec.year == 2024]
    tr_full = exp_races
    r_2025 = [r for r in openf1_races if r.spec.split == "holdout_2025"]
    r_2026 = [r for r in openf1_races if r.spec.split == "reg_shift_2026"]

    print(
        f"Extracting <=2023 & val_2024 features ({len(tr_le_2023)} + {len(val_2024)} races)...",
        flush=True,
    )
    pr_cv = fit_priors(tr_le_2023)
    cache_le23 = _extract_all_cached(tr_le_2023, pr_cv, data_dir)
    cache_val24 = _extract_all_cached(val_2024, pr_cv, data_dir)

    windows: tuple[tuple[str, int, float | None], ...] = (
        ("era_2023_2024", 2023, None),
        ("ground_effect_2022_2024", 2022, None),
        ("all_2018_2024_unweighted", 2018, None),
        ("all_2018_2024_recency_lam030", 2018, 0.30),
        ("all_2018_2024_recency_lam055", 2018, 0.55),
    )

    cv_val2024: dict[str, dict[str, dict[str, float]]] = {}
    for w_name, min_y, lam in windows:
        print(f"[Expanded CV val_2024] evaluating {w_name}...", flush=True)
        cv_val2024[w_name] = _eval_cached_window(cache_le23, cache_val24, min_y, lam, 2023)

    family_metric_key = {
        "pace_ml1": ("h5_crps", True),
        "pit_ml2a": ("logloss", True),
        "comp_ml2b": ("logloss", True),
        "overtake_ml3a": ("logloss", True),
        "cliff_ml5": ("logloss", True),
        "sc_ml8": ("lap_logloss", True),
    }
    cv_winners: dict[str, str] = {}
    for fam, (m_key, lower_is_better) in family_metric_key.items():
        cv_winners[fam] = min(
            cv_val2024,
            key=lambda w_name: (
                cv_val2024[w_name][fam][m_key]
                if lower_is_better
                else -cv_val2024[w_name][fam][m_key]
            ),
        )

    print(
        f"Extracting cached <=2024 + 2025 + 2026 features ({len(tr_full)} train races)...",
        flush=True,
    )
    pr_full = fit_priors(tr_full)
    cache_full = _extract_all_cached(tr_full, pr_full, data_dir)
    cache_25 = _extract_all_cached(r_2025, pr_full, data_dir)
    cache_26 = _extract_all_cached(r_2026, pr_full, data_dir)

    holdout_2025: dict[str, dict[str, dict[str, float]]] = {}
    holdout_2026: dict[str, dict[str, dict[str, float]]] = {}
    for w_name, min_y, lam in windows:
        print(f"[Expanded Holdout Verification] {w_name}...", flush=True)
        holdout_2025[w_name] = _eval_cached_window(cache_full, cache_25, min_y, lam, 2024)
        holdout_2026[w_name] = _eval_cached_window(cache_full, cache_26, min_y, lam, 2024)

    return {
        "schema_version": "2.0.0",
        "n_train_expanded_races": len(tr_full),
        "cv_val2024": cv_val2024,
        "cv_winners": cv_winners,
        "holdout_2025": holdout_2025,
        "holdout_2026": holdout_2026,
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Controlled temporal ablation (<=2024 CV).")
    parser.add_argument("--data-dir", type=Path, default=DEFAULT_DATA_DIR)
    parser.add_argument("--hist-dir", type=Path, default=DEFAULT_HIST_DIR)
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT_PATH)
    parser.add_argument(
        "--expanded",
        action="store_true",
        help="Run 2018-2024 expanded lap-corpus temporal ablation.",
    )
    args = parser.parse_args(argv)

    rep: dict[str, object]
    if args.expanded:
        rep = run_expanded_temporal_ablation(data_dir=args.data_dir)
    else:
        rep = run_temporal_ablation(data_dir=args.data_dir, hist_dir=args.hist_dir)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(rep, indent=2), encoding="utf-8")

    print("\n=== TEMPORAL ABLATION WINNERS (Selected Strictly on <=2024 CV) ===", flush=True)
    if args.expanded:
        print("Expanded CV winners:", json.dumps(rep["cv_winners"], indent=2))
    else:
        print("OpenF1 winners:", json.dumps(rep["part_a_openf1_cv_winners"], indent=2))
        print("Hist winners:", json.dumps(rep["part_b_hist_cv_winners"], indent=2))
    print(f"Saved -> {args.out}", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
