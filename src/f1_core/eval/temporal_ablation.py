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

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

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
from f1_core.ingest.manifest import discover_cached_races
from f1_core.metrics import brier_score, log_loss_score, multiclass_loss_vectors, summarize_points
from f1_core.models.overtake import (
    OvertakeModelBundle,
    extract_battle_observations,
    observations_to_matrix,
)
from f1_core.models.pace_bayes import fit_priors
from f1_core.models.pace_hybrid import evaluate_hybrid_pace, fit_hybrid_residual_models
from f1_core.models.pit_policy import (
    DRY_COMPOUND_CLASSES,
    PitPolicyBundle,
    _apply_temperature_scaling,
    _filter_dry_pit_rows,
    build_pit_hazard_dataset,
)
from f1_core.models.sc_timing import _build_lap_targets, fit_sc_timing_bundle
from f1_core.models.survival_cliff import fit_and_benchmark_tyre_cliff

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
    pit_b = PitPolicyBundle.fit_from_races(train_races, priors, race_weights=race_weights)
    eval_pit_rows = build_pit_hazard_dataset(eval_races, priors)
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


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Controlled temporal ablation (<=2024 CV).")
    parser.add_argument("--data-dir", type=Path, default=DEFAULT_DATA_DIR)
    parser.add_argument("--hist-dir", type=Path, default=DEFAULT_HIST_DIR)
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT_PATH)
    args = parser.parse_args(argv)

    rep = run_temporal_ablation(data_dir=args.data_dir, hist_dir=args.hist_dir)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(rep, indent=2), encoding="utf-8")

    print("\n=== TEMPORAL ABLATION WINNERS (Selected Strictly on <=2024 CV) ===", flush=True)
    print("OpenF1 winners:", json.dumps(rep["part_a_openf1_cv_winners"], indent=2))
    print("Hist winners:", json.dumps(rep["part_b_hist_cv_winners"], indent=2))
    print(f"Saved -> {args.out}", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
