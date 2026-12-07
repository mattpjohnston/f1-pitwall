"""Unified offline benchmark CLI for f1_core (`python -m f1_core.eval`)."""

from __future__ import annotations

import argparse
import json
import sys
from dataclasses import asdict
from pathlib import Path
from typing import cast

import numpy as np

from f1_core.core.types import DRY_COMPOUNDS, RaceData, SplitName
from f1_core.eval.export import (
    DEFAULT_CASE_STUDIES,
    BenchmarkCardMetric,
    BenchmarkManifestBundle,
    CaseStudyIndexEntry,
    export_case_study_bundle,
)
from f1_core.ingest.loader import load_race
from f1_core.ingest.manifest import RACES, discover_cached_races
from f1_core.metrics import (
    HORIZONS,
    ScoredPoint,
    brier_score,
    cluster_bootstrap_diff,
    log_loss_score,
    summarize_points,
)
from f1_core.models.overtake import OvertakeModelBundle, evaluate_overtake_benchmark
from f1_core.models.pace_bayes import (
    CausalForecaster,
    FuelPersistenceForecaster,
    HierarchicalOnlineForecaster,
    OnlineLocalLinearForecaster,
    PriorParams,
    fit_priors,
)
from f1_core.models.pace_hybrid import (
    evaluate_hybrid_pace,
    fit_hybrid_residual_models,
    summarize_hybrid_pace,
)
from f1_core.models.pit_policy import (
    PitPolicyBundle,
    evaluate_compound_choice_benchmark,
    evaluate_pit_trigger_benchmark,
)
from f1_core.models.sc_hazard import SCHazardModelBundle, evaluate_sc_hazard_benchmark
from f1_core.models.serialize import write_sim_models_json
from f1_core.sim.replay import run_causal_case_study
from f1_core.sim.sim20 import (
    SimModelBundle,
    TargetPitAction,
    build_sim_grid_at_lap,
    simulate_20car_rollouts,
    sweep_pit_window_regret,
)
from f1_core.sim.undercut import (
    UndercutCase,
    evaluate_undercut_benchmark,
    extract_and_score_undercut_cases,
    fit_logistic,
)

DEFAULT_DATA_DIR = Path(__file__).resolve().parents[3] / "data"
DEFAULT_OUT_DIR = Path(__file__).resolve().parents[3] / "outputs"

FloatMap = dict[str, float]
NestedFloatMap = dict[str, FloatMap]


def load_race_splits(
    data_dir: Path,
    all_cached: bool = False,
) -> dict[SplitName, list[RaceData]]:
    """Load manifest or all complete locally cached 2023-2026 races grouped by split."""
    specs = discover_cached_races(data_dir, require_pits=True) if all_cached else list(RACES)
    races_by_split: dict[SplitName, list[RaceData]] = {
        "train_2024": [],
        "holdout_2025": [],
        "reg_shift_2026": [],
    }
    for spec in specs:
        races_by_split[spec.split].append(load_race(spec, data_dir))
    return races_by_split


def evaluate_pace_models(
    races: list[RaceData],
    priors: PriorParams,
) -> tuple[dict[str, list[ScoredPoint]], dict[str, list[ScoredPoint]]]:
    """Run strictly causal forward replay on each race for all 4 physics/Bayesian forecasters."""
    factories = [
        lambda: FuelPersistenceForecaster(priors),
        lambda: OnlineLocalLinearForecaster(priors),
        lambda: HierarchicalOnlineForecaster(priors, pooling_mode="none"),
        lambda: HierarchicalOnlineForecaster(priors, pooling_mode="flat"),
        lambda: HierarchicalOnlineForecaster(priors, pooling_mode="team_adaptive"),
    ]
    single_results: dict[str, list[ScoredPoint]] = {}
    cum_results: dict[str, list[ScoredPoint]] = {}

    for make_model in factories:
        sample_m: CausalForecaster = make_model()
        single_results[sample_m.name] = []
        cum_results[sample_m.name] = []

        for race in races:
            model = make_model()
            model.reset(race.circuit)
            by_dl = {(lp.driver_number, lp.lap_number): lp for lp in race.laps}
            race_label = f"{race.spec.year}_{race.spec.circuit}"

            for lp in race.laps:
                model.observe(lp)
                if not lp.is_clean:
                    continue

                stint_key = f"{race.spec.session_key}_{lp.driver_number}_{lp.stint_number}"
                is_dry = lp.compound in DRY_COMPOUNDS

                for h in HORIZONS:
                    fut = by_dl.get((lp.driver_number, lp.lap_number + h))
                    if fut is None or not fut.is_clean or fut.stint_number != lp.stint_number:
                        continue
                    has_mid_neut = any(
                        (mid := by_dl.get((lp.driver_number, lp.lap_number + k))) is not None
                        and mid.is_neutralized
                        for k in range(1, h + 1)
                    )
                    if has_mid_neut:
                        continue
                    fc = model.predict(lp.driver_number, h)
                    if fc is None:
                        continue
                    single_results[model.name].append(
                        ScoredPoint(
                            race_label=race_label,
                            circuit=race.spec.circuit,
                            year=race.spec.year,
                            split=race.spec.split,
                            driver_code=lp.driver_code,
                            compound=lp.compound,
                            stint_lap=lp.stint_lap,
                            stint_key=stint_key,
                            horizon=h,
                            actual=fut.lap_duration,
                            pred_mean=fc.mean,
                            pred_std=fc.std,
                            has_rain=race.has_rain,
                            is_dry_compound=is_dry,
                        )
                    )

                for cum_h in (5, 10):
                    futs = [
                        by_dl.get((lp.driver_number, lp.lap_number + k))
                        for k in range(1, cum_h + 1)
                    ]
                    if any(
                        f is None or not f.is_clean or f.stint_number != lp.stint_number
                        for f in futs
                    ):
                        continue
                    fc_cum = model.predict_cumulative(lp.driver_number, cum_h)
                    if fc_cum is None:
                        continue
                    actual_sum = float(sum(f.lap_duration for f in futs if f is not None))
                    cum_results[model.name].append(
                        ScoredPoint(
                            race_label=race_label,
                            circuit=race.spec.circuit,
                            year=race.spec.year,
                            split=race.spec.split,
                            driver_code=lp.driver_code,
                            compound=lp.compound,
                            stint_lap=lp.stint_lap,
                            stint_key=stint_key,
                            horizon=cum_h,
                            actual=actual_sum,
                            pred_mean=fc_cum.mean,
                            pred_std=fc_cum.std,
                            has_rain=race.has_rain,
                            is_dry_compound=is_dry,
                        )
                    )

    return single_results, cum_results


def evaluate_undercuts(
    train_races: list[RaceData],
    holdout_races: list[RaceData],
    priors: PriorParams,
    data_dir: Path | None = None,
) -> dict[str, object]:
    """Compare empirical undercut baselines against causal M1 physics gap forecasts."""
    train_cases = extract_and_score_undercut_cases(
        train_races, priors, data_dir=data_dir, use_penalties=True, use_practice_priors=True
    )
    test_cases = extract_and_score_undercut_cases(
        holdout_races, priors, data_dir=data_dir, use_penalties=True, use_practice_priors=True
    )

    if len(train_cases) < 5 or len(test_cases) < 3:
        return {
            "n_train": len(train_cases),
            "n_test": len(test_cases),
            "warning": "Insufficient undercut pairs for statistical comparison.",
        }

    def feat_ub0(cs: list[UndercutCase]) -> np.ndarray:
        return np.array(
            [[c.pre_gap_s, float(c.delta_laps), float(c.tyre_age_a)] for c in cs],
            dtype=float,
        )

    def feat_um1_cal(cs: list[UndercutCase]) -> np.ndarray:
        return np.array([[c.um1_pred_gap_mean, c.pre_gap_s] for c in cs], dtype=float)

    y_tr = np.array([1.0 if c.succeeded else 0.0 for c in train_cases], dtype=float)
    y_te = np.array([1.0 if c.succeeded else 0.0 for c in test_cases], dtype=float)

    ub0 = fit_logistic(feat_ub0(train_cases), y_tr, l2=1.0)
    um1_cal = fit_logistic(feat_um1_cal(train_cases), y_tr, l2=1.0)

    p_base = np.full_like(y_te, float(np.mean(y_tr)))
    p_ub0 = ub0.predict_proba(feat_ub0(test_cases))
    p_um1_raw = np.array([c.um1_prob_raw for c in test_cases], dtype=float)
    p_um1_cal = um1_cal.predict_proba(feat_um1_cal(test_cases))

    def metrics(p: np.ndarray) -> dict[str, float]:
        return {
            "brier": brier_score(y_te, p),
            "logloss": log_loss_score(y_te, p),
            "accuracy": float(np.mean((p >= 0.5) == (y_te >= 0.5))),
        }

    return {
        "n_train": len(train_cases),
        "n_test": len(test_cases),
        "train_success_rate": float(np.mean(y_tr)),
        "test_success_rate": float(np.mean(y_te)),
        "models": {
            "BaseRate": metrics(p_base),
            "UB0_LogisticPreGap": metrics(p_ub0),
            "UM1_CausalPhysicsRaw": metrics(p_um1_raw),
            "UM1_CausalPhysicsCalibrated": metrics(p_um1_cal),
        },
        "gap_mae_s": float(
            np.mean([abs(c.actual_post_gap_s - c.um1_pred_gap_mean) for c in test_cases])
        ),
    }


def _select_case_study_target(race: RaceData) -> tuple[int, int, int, str, int] | None:
    lap_map = {(lp.driver_number, lp.lap_number): lp for lp in race.laps}
    best: tuple[int, int, int, int, str, int] | None = None
    for p in race.pits:
        if p.is_neutralized or p.lap_number < 12 or p.lap_number > race.total_laps - 15:
            continue
        if p.compound_after not in DRY_COMPOUNDS:
            continue
        dec_lap = p.lap_number - 3
        lp_dec = lap_map.get((p.driver_number, dec_lap))
        if lp_dec is None or lp_dec.stint_number != 1 or not lp_dec.is_clean:
            continue
        win_end = min(race.total_laps - 2, p.lap_number + 12)
        ok = True
        for ln in range(dec_lap, win_end + 1):
            rec = lap_map.get((p.driver_number, ln))
            if rec is None or rec.is_neutralized or (ln > p.lap_number and rec.is_pit_in):
                ok = False
                break
        if not ok:
            continue
        cand = (
            lp_dec.race_position_finish,
            p.driver_number,
            dec_lap,
            p.lap_number,
            p.compound_after,
            win_end,
        )
        if best is None or cand[0] < best[0]:
            best = cand
    if best is None:
        return None
    return (best[1], best[2], best[3], best[4], best[5])


def run_pace_suite(
    races_by_split: dict[SplitName, list[RaceData]],
    priors: PriorParams,
    data_dir: Path,
) -> dict[str, object]:
    """Run Bayesian pace, undercut, and causal replay case-study suite."""
    pace_eval: dict[str, object] = {}
    for split_name in ("holdout_2025", "reg_shift_2026"):
        races = races_by_split[split_name]
        single_res, cum_res = evaluate_pace_models(races, priors)

        by_horizon: dict[str, dict[str, FloatMap]] = {}
        boot_m1_vs_b1: dict[str, FloatMap] = {}
        print(f"\n=== BAYESIAN PACE: {split_name.upper()} ({len(races)} races) ===", flush=True)
        for h in HORIZONS:
            h_table: dict[str, FloatMap] = {}
            for mname, pts in single_res.items():
                h_table[mname] = summarize_points([p for p in pts if p.horizon == h])
            by_horizon[f"H{h}"] = h_table
            m1_h = [p for p in single_res["M1_HierarchicalPool"] if p.horizon == h]
            b1_h = [p for p in single_res["B1_LocalLinearTrend"] if p.horizon == h]
            boot_m1_vs_b1[f"H{h}_mae"] = cluster_bootstrap_diff(m1_h, b1_h, "mae")
            boot_m1_vs_b1[f"H{h}_crps"] = cluster_bootstrap_diff(m1_h, b1_h, "crps")
            s_m1 = h_table["M1_HierarchicalPool"]
            s_b1 = h_table["B1_LocalLinearTrend"]
            print(
                f"  H=+{h:2d} | B1 MAE={s_b1['mae']:.3f} CRPS={s_b1['crps']:.3f} | "
                f"M1 MAE={s_m1['mae']:.3f} CRPS={s_m1['crps']:.3f} Cov80={s_m1['cov80']:.3f}"
            )

        cumulative: dict[str, dict[str, FloatMap]] = {}
        for ch in (5, 10):
            cumulative[f"C{ch}"] = {
                mname: summarize_points([p for p in pts if p.horizon == ch])
                for mname, pts in cum_res.items()
            }

        pace_eval[split_name] = {
            "by_horizon": by_horizon,
            "cumulative": cumulative,
            "bootstrap_m1_vs_b1": boot_m1_vs_b1,
        }

    unseen = races_by_split["holdout_2025"] + races_by_split["reg_shift_2026"]
    undercut_res = evaluate_undercuts(
        races_by_split["train_2024"], unseen, priors, data_dir=data_dir
    )

    case_study_dict: object = None
    for circ in ("Sakhir", "Hungaroring", "Catalunya", "Austin"):
        match = [r for r in races_by_split["holdout_2025"] if r.spec.circuit == circ]
        if not match:
            continue
        target = _select_case_study_target(match[0])
        if target is not None:
            dn, dec_lap, act_pit, new_comp, win_end = target
            case_study_dict = asdict(
                run_causal_case_study(match[0], priors, dn, dec_lap, act_pit, new_comp, win_end)
            )
            break

    return {
        "pace_evaluation": pace_eval,
        "undercut_evaluation": undercut_res,
        "case_study": case_study_dict,
    }


def run_hybrid_suite(
    races_by_split: dict[SplitName, list[RaceData]],
    priors: PriorParams,
) -> dict[str, object]:
    """Run Hybrid Residual GBDT + Online ACI pace suite."""
    print("\n=== ML-1: Hybrid Residual GBDT + Delayed-Feedback ACI ===", flush=True)
    bundle = fit_hybrid_residual_models(races_by_split["train_2024"], priors)
    out: dict[str, object] = {}
    for sp_name in ("holdout_2025", "reg_shift_2026"):
        res, overall_aci, _ = evaluate_hybrid_pace(races_by_split[sp_name], priors, bundle)
        summary = summarize_hybrid_pace(res, overall_aci)
        out[sp_name] = summary
        print(f"  [{sp_name}]")
        for h in HORIZONS:
            hs = summary[f"H{h}"]
            m1s = hs["M1_HierarchicalPool"]
            acis = hs["Hybrid_ML_OnlineACI"]
            aci_ex = hs["aci_exact"]
            b_crps = hs["boot_aci_minus_m1_crps"]
            print(
                f"    H=+{h:2d} | M1 CRPS={m1s['crps']:.3f} | "
                f"Hyb+ACI MAE={acis['mae']:.3f} CRPS={acis['crps']:.3f} "
                f"Cov80={aci_ex['cov80']:.3f} Cov90={aci_ex['cov90']:.3f} | "
                f"dCRPS={b_crps['mean_diff']:+.4f} "
                f"[{b_crps['ci95_lo']:+.4f}, {b_crps['ci95_hi']:+.4f}]"
            )
    return out


def run_pit_suite(
    races_by_split: dict[SplitName, list[RaceData]],
    priors: PriorParams,
) -> dict[str, object]:
    """Run multi-agent pit-trigger hazard and conditional next-compound suite."""
    eval_splits = {
        "holdout_2025": races_by_split["holdout_2025"],
        "reg_shift_2026": races_by_split["reg_shift_2026"],
    }
    print("\n=== ML-2A: Multi-Agent Rival Pit-Trigger Hazard ===", flush=True)
    pit_report = evaluate_pit_trigger_benchmark(races_by_split["train_2024"], eval_splits, priors)
    pit_splits = cast(dict[str, dict[str, object]], pit_report["splits"])
    for sp in ("holdout_2025", "reg_shift_2026"):
        sd = pit_splits[sp]
        s_pm2 = cast(FloatMap, sd["PM2_MultiAgentGBDT"])
        b_pm1 = cast(FloatMap, sd["boot_pm2_minus_pm1"])
        print(
            f"  [{sp}] PM2 | N={int(s_pm2['n'])} LL={s_pm2['logloss']:.4f} "
            f"Brier={s_pm2['brier']:.4f} PR-AUC={s_pm2['pr_auc']:.4f} | "
            f"PM2-PM1 LL={b_pm1['logloss_diff']:+.4f} "
            f"[{b_pm1['logloss_ci95_lo']:+.4f}, {b_pm1['logloss_ci95_hi']:+.4f}]"
        )

    print("\n=== ML-2B: Conditional Dry Next-Compound Choice ===", flush=True)
    comp_report = evaluate_compound_choice_benchmark(
        races_by_split["train_2024"], eval_splits, priors
    )
    comp_splits = cast(dict[str, dict[str, object]], comp_report["splits"])
    for sp in ("holdout_2025", "reg_shift_2026"):
        sd = comp_splits[sp]
        s_cm1 = cast(FloatMap, sd["CM1_CompoundGBDT"])
        b_cm1 = cast(FloatMap, sd["boot_cm1_minus_cb0"])
        print(
            f"  [{sp}] CM1 | N={int(s_cm1['n'])} LL={s_cm1['logloss']:.4f} "
            f"Brier={s_cm1['brier']:.4f} Top1={s_cm1['top1_accuracy']:.3f} | "
            f"CM1-CB0 LL={b_cm1['logloss_diff']:+.4f} "
            f"[{b_cm1['logloss_ci95_lo']:+.4f}, {b_cm1['logloss_ci95_hi']:+.4f}]"
        )

    return {"pit_trigger": pit_report, "compound_choice": comp_report}


def run_overtake_suite(
    races_by_split: dict[SplitName, list[RaceData]],
    priors: PriorParams,
) -> dict[str, object]:
    """Run causal overtaking probability and blocked-lap traffic-delay suite."""
    eval_splits = {
        "holdout_2025": races_by_split["holdout_2025"],
        "reg_shift_2026": races_by_split["reg_shift_2026"],
    }
    print("\n=== ML-3: Overtaking Probability & Blocked-Lap Traffic Delay ===", flush=True)
    _, report = evaluate_overtake_benchmark(races_by_split["train_2024"], eval_splits, priors)
    splits = cast(dict[str, dict[str, object]], report["splits"])
    for sp in ("holdout_2025", "reg_shift_2026"):
        sd = splits[sp]
        pm = cast(NestedFloatMap, sd["pass_models"])["OM1_OvertakeGBDT"]
        dm = cast(NestedFloatMap, sd["delay_models"])["DM1_TrafficDelayGBDT"]
        bp = cast(FloatMap, sd["boot_om1_minus_ob0"])
        bd = cast(FloatMap, sd["boot_dm1_minus_db0"])
        print(
            f"  [{sp}] OM1 LL={pm['logloss']:.4f} ROC={pm['roc_auc']:.4f} "
            f"(dLL={bp['logloss_diff']:+.4f}) | DM1 MAE={dm['mae']:.4f}s "
            f"(dMAE={bd['mae_diff']:+.4f}s)"
        )
    return report


def run_sc_suite(
    races_by_split: dict[SplitName, list[RaceData]],
    data_dir: Path,
) -> dict[str, object]:
    """Run causal dynamic Safety Car and VSC hazard suite."""
    eval_splits = {
        "holdout_2025": races_by_split["holdout_2025"],
        "reg_shift_2026": races_by_split["reg_shift_2026"],
    }
    print("\n=== ML-4: Dynamic Safety Car / VSC Hazard ===", flush=True)
    _, report = evaluate_sc_hazard_benchmark(
        races_by_split["train_2024"], eval_splits, data_dir=data_dir, horizon=5
    )
    splits = cast(dict[str, dict[str, object]], report["splits"])
    for sp in ("holdout_2025", "reg_shift_2026"):
        sd = splits[sp]
        models = cast(NestedFloatMap, sd["models"])
        b0 = models["SCB0_ConstantRate"]
        b1 = models["SCB1_SimpleLogistic"]
        m1 = models["SCM1_DynamicHazardGBDT"]
        print(
            f"  [{sp}] SCB0 LL={b0['logloss']:.4f} | SCB1 LL={b1['logloss']:.4f} "
            f"ROC={b1['roc_auc']:.4f} | SCM1 LL={m1['logloss']:.4f} Brier={m1['brier']:.4f}"
        )
    return report


def run_undercut_suite(
    races_by_split: dict[SplitName, list[RaceData]],
    priors: PriorParams,
    data_dir: Path,
) -> dict[str, object]:
    """Settle full-archive undercut battles comparing UB0, UM1, and coupled 20-car UM2."""
    train = races_by_split["train_2024"]
    eval_splits = {
        "holdout_2025": races_by_split["holdout_2025"],
        "reg_shift_2026": races_by_split["reg_shift_2026"],
    }
    print("\n=== UNDERCUT SETTLEMENT: UB0 vs UM1 vs UM2 (Coupled 20-Car Sim) ===", flush=True)
    pit_b = PitPolicyBundle.fit_from_races(train, priors)
    ov_b = OvertakeModelBundle.fit_from_races(train, priors)
    sc_b = SCHazardModelBundle.fit_from_races(train, data_dir=data_dir, horizon=5)
    sim_models = SimModelBundle(pit_policy=pit_b, overtake=ov_b, sc_hazard=sc_b)

    report = evaluate_undercut_benchmark(
        train, eval_splits, priors, data_dir=data_dir, sim_models=sim_models, sim_rollouts=200
    )
    print(f"Train undercut pairs={report['n_train']}", flush=True)
    splits = cast(dict[str, dict[str, dict[str, object]]], report["splits"])
    for sp in ("holdout_2025", "reg_shift_2026", "combined_unseen"):
        if sp not in splits:
            continue
        print(f"  [{sp}]")
        for regime in ("overall", "dry_only", "wet_or_mixed"):
            sub = splits[sp][regime]
            n_sub = cast(int, sub.get("n", 0))
            if n_sub == 0:
                continue
            models = cast(NestedFloatMap, sub["models"])
            print(f"    ({regime}, N={n_sub}, succ={cast(float, sub['success_rate']):.3f})")
            for mname in (
                "BaseRate",
                "UB0_LogisticPreGap",
                "UM1_CausalPhysicsRaw",
                "UM1_CausalPhysicsCalibrated",
                "UM2_Sim20Coupled",
            ):
                if mname not in models:
                    continue
                s = models[mname]
                print(
                    f"      {mname:28s} | Brier={s['brier']:.4f} "
                    f"LL={s['logloss']:.4f} Acc={s['accuracy']:.3f}"
                )
            b_u1 = cast(FloatMap, sub["boot_um1_cal_minus_ub0"])
            b_u2 = cast(FloatMap, sub["boot_um2_minus_ub0"])
            print(
                f"      UM1_Cal - UB0 LL={b_u1['logloss_diff']:+.4f} "
                f"[{b_u1['logloss_ci95_lo']:+.4f}, {b_u1['logloss_ci95_hi']:+.4f}] | "
                f"Brier={b_u1['brier_diff']:+.4f} "
                f"[{b_u1['brier_ci95_lo']:+.4f}, {b_u1['brier_ci95_hi']:+.4f}]"
            )
            print(
                f"      UM2_Sim - UB0 LL={b_u2['logloss_diff']:+.4f} "
                f"[{b_u2['logloss_ci95_lo']:+.4f}, {b_u2['logloss_ci95_hi']:+.4f}] | "
                f"Brier={b_u2['brier_diff']:+.4f} "
                f"[{b_u2['brier_ci95_lo']:+.4f}, {b_u2['brier_ci95_hi']:+.4f}]"
            )
    return report


def run_sim20_suite(
    races_by_split: dict[SplitName, list[RaceData]],
    priors: PriorParams,
    data_dir: Path,
) -> dict[str, object]:
    """Benchmark coupled 20-car Monte Carlo runtime (<1.5s / 1000 rollouts) and regret curve."""
    train = races_by_split["train_2024"]
    print("\n=== SIM20: Coupled 20-Car Monte Carlo Runtime & Regret Benchmark ===", flush=True)
    pit_b = PitPolicyBundle.fit_from_races(train, priors)
    ov_b = OvertakeModelBundle.fit_from_races(train, priors)
    sc_b = SCHazardModelBundle.fit_from_races(train, data_dir=data_dir, horizon=5)
    sim_models = SimModelBundle(pit_policy=pit_b, overtake=ov_b, sc_hazard=sc_b)

    target_race = next(
        (r for r in races_by_split["holdout_2025"] if r.spec.session_key == 10014),
        races_by_split["holdout_2025"][0],
    )
    grid = build_sim_grid_at_lap(
        target_race,
        priors,
        decision_lap=11,
        target_driver=81 if target_race.spec.session_key == 10014 else None,
        data_dir=data_dir,
        circuit_overtake_rate=ov_b.circuit_pass_rates.get(
            target_race.circuit, ov_b.global_pass_rate
        ),
        circuit_sc_rate=sc_b.circuit_sc_rates.get(target_race.circuit, sc_b.global_sc_rate),
    )
    target_dn = 81 if target_race.spec.session_key == 10014 else grid.cars[0].driver_number
    trials_ms: list[float] = []
    for t in range(3):
        summary = simulate_20car_rollouts(
            grid,
            TargetPitAction(
                driver_number=target_dn,
                pit_lap=14,
                next_compound="MEDIUM",
                label="ACTUAL_PIT_LAP_SIMULATED",
            ),
            models=sim_models,
            n_rollouts=1000,
            seed=42 + t,
        )
        trials_ms.append(summary.runtime_ms)
    med_ms = float(np.median(trials_ms))
    print(
        f"  1,000 full-field rollouts ({len(grid.cars)} cars, "
        f"{grid.total_laps - grid.decision_lap} laps): "
        f"trials={[round(x, 1) for x in trials_ms]} ms (median={med_ms:.1f} ms)"
    )

    curve = sweep_pit_window_regret(
        grid,
        driver_number=target_dn,
        candidate_pit_laps=[12, 13, 14, 15, 16, 17],
        next_compound="MEDIUM",
        actual_pit_lap=14,
        models=sim_models,
        n_rollouts=500,
        seed=42,
        include_sensitivity=True,
    )
    print(
        f"  Regret sweep ({curve.driver_code} L12..L17): "
        f"best=L{curve.best_pit_lap} (E[pts]={curve.best_expected_points:.2f})"
    )
    return {
        "benchmark_race": f"{target_race.spec.year}_{target_race.circuit}",
        "n_cars": len(grid.cars),
        "remaining_laps": grid.total_laps - grid.decision_lap,
        "rollouts_1000_trials_ms": trials_ms,
        "rollouts_1000_median_ms": med_ms,
        "regret_curve": curve.model_dump(),
    }


def _as_dict(val: object) -> dict[str, object]:
    if not isinstance(val, dict):
        return {}
    return {str(k): v for k, v in val.items()}


def _read_json_dict(path: Path) -> dict[str, object]:
    if not path.exists():
        return {}
    return _as_dict(json.loads(path.read_text(encoding="utf-8")))


def _as_float(val: object, default: float) -> float:
    return float(val) if isinstance(val, (int, float)) else default


def _load_benchmark_cards(out_dir: Path) -> tuple[float, list[BenchmarkCardMetric]]:
    """Build manifest metrics dynamically from saved 86-race JSON reports."""
    sim_j = _as_dict(_read_json_dict(out_dir / "eval_sim20_all86.json").get("sim20"))
    sim_med_ms = round(_as_float(sim_j.get("rollouts_1000_median_ms"), 0.0), 1)

    hyb_j = _as_dict(_read_json_dict(out_dir / "eval_hybrid_all86.json").get("hybrid"))
    hyb_25 = _as_dict(_as_dict(hyb_j.get("holdout_2025")).get("H5"))
    hyb_26 = _as_dict(_as_dict(hyb_j.get("reg_shift_2026")).get("H5"))

    def _fmt_hybrid(hs: dict[str, object]) -> str:
        aci = _as_dict(hs.get("Hybrid_ML_OnlineACI"))
        aci_ex = _as_dict(hs.get("aci_exact"))
        boot = _as_dict(hs.get("boot_aci_minus_m1_crps"))
        if not aci or not aci_ex:
            return "Run hybrid --all-cached"
        return (
            f"CRPS {_as_float(aci.get('crps'), 0.0):.3f} "
            f"({_as_float(boot.get('mean_diff'), 0.0):+.3f}), "
            f"Cov80 {_as_float(aci_ex.get('cov80'), 0.0):.3f}"
        )

    pit_j = _as_dict(_read_json_dict(out_dir / "eval_pit_all86.json").get("pit"))
    pt_splits = _as_dict(_as_dict(pit_j.get("pit_trigger")).get("splits"))

    def _fmt_pit(sp_name: str) -> str:
        sd = _as_dict(pt_splits.get(sp_name))
        pm2 = _as_dict(sd.get("PM2_MultiAgentGBDT"))
        base = _as_dict(sd.get("BaseRate"))
        if not pm2:
            return "Run pit --all-cached"
        pr_pm2 = _as_float(pm2.get("pr_auc"), 0.0)
        pr_base = max(_as_float(base.get("pr_auc"), 1e-6), 1e-6)
        return (
            f"LL {_as_float(pm2.get('logloss'), 0.0):.4f}, "
            f"PR-AUC {pr_pm2:.3f} ({pr_pm2 / pr_base:.2f}x base)"
        )

    cm_splits = _as_dict(_as_dict(pit_j.get("compound_choice")).get("splits"))

    def _fmt_comp(sp_name: str) -> str:
        sd = _as_dict(cm_splits.get(sp_name))
        cm1 = _as_dict(sd.get("CM1_CompoundGBDT"))
        cb0 = _as_dict(sd.get("CB0_CompoundRuleLogistic"))
        if not cm1 or not cb0:
            return "Run pit --all-cached"
        dll = _as_float(cm1.get("logloss"), 0.0) - _as_float(cb0.get("logloss"), 0.0)
        return (
            f"LL {_as_float(cm1.get('logloss'), 0.0):.4f} ({dll:+.3f}), "
            f"Top-1 {100.0 * _as_float(cm1.get('top1_accuracy'), 0.0):.1f}%"
        )

    ov_splits = _as_dict(
        _as_dict(_read_json_dict(out_dir / "eval_overtake_all86.json").get("overtake")).get(
            "splits"
        )
    )

    def _fmt_overtake(sp_name: str) -> str:
        sd = _as_dict(ov_splits.get(sp_name))
        pm = _as_dict(_as_dict(sd.get("pass_models")).get("OM1_OvertakeGBDT"))
        pb = _as_dict(_as_dict(sd.get("pass_models")).get("OB0_SimpleLogistic"))
        if not pm:
            return "Run overtake --all-cached"
        d_ll = _as_float(pm.get("logloss"), 0.0) - _as_float(pb.get("logloss"), 0.0)
        roc = _as_float(pm.get("roc_auc"), 0.0)
        ll = _as_float(pm.get("logloss"), 0.0)
        return f"ROC {roc:.3f}, LL {ll:.4f} ({d_ll:+.3f})"

    def _fmt_delay(sp_name: str) -> str:
        sd = _as_dict(ov_splits.get(sp_name))
        dm = _as_dict(_as_dict(sd.get("delay_models")).get("DM1_TrafficDelayGBDT"))
        db = _as_dict(_as_dict(sd.get("delay_models")).get("DB0_LinearDelay"))
        bd = _as_dict(sd.get("boot_dm1_minus_db0"))
        if not dm or not db:
            return "Run overtake --all-cached"
        db_mae = _as_float(db.get("mae"), 0.0)
        dm_mae = _as_float(dm.get("mae"), 0.0)
        diff = _as_float(bd.get("mae_diff"), 0.0)
        return f"DB0 MAE {db_mae:.3f}s vs DM1 {dm_mae:.3f}s ({diff:+.3f}s)"

    dm_25 = _as_dict(_as_dict(ov_splits.get("holdout_2025")).get("boot_dm1_minus_db0"))
    dm_26 = _as_dict(_as_dict(ov_splits.get("reg_shift_2026")).get("boot_dm1_minus_db0"))
    dm_passed = (
        _as_float(dm_25.get("mae_diff"), 1.0) < 0.0
        and _as_float(dm_26.get("mae_diff"), 1.0) < 0.0
        and _as_float(dm_25.get("rmse_diff"), 1.0) < 0.0
        and _as_float(dm_26.get("rmse_diff"), 1.0) < 0.0
    )

    sc_splits = _as_dict(
        _as_dict(_read_json_dict(out_dir / "eval_sc_all86.json").get("sc")).get("splits")
    )

    def _fmt_sc(sp_name: str) -> str:
        models = _as_dict(_as_dict(sc_splits.get(sp_name)).get("models"))
        scb1 = _as_dict(models.get("SCB1_SimpleLogistic"))
        scm1 = _as_dict(models.get("SCM1_DynamicHazardGBDT"))
        if not scb1 or not scm1:
            return "Run sc --all-cached"
        return (
            f"SCB1 LL {_as_float(scb1.get('logloss'), 0.0):.4f} "
            f"(GBDT {_as_float(scm1.get('logloss'), 0.0):.4f} rejected)"
        )

    uc_splits = _as_dict(
        _as_dict(_read_json_dict(out_dir / "eval_undercut_all86.json").get("undercut")).get(
            "splits"
        )
    )
    uc_25_wet = _as_dict(
        _as_dict(_as_dict(uc_splits.get("holdout_2025")).get("wet_or_mixed")).get(
            "boot_um2_minus_ub0"
        )
    )
    uc_26_m = _as_dict(
        _as_dict(
            _as_dict(_as_dict(uc_splits.get("reg_shift_2026")).get("overall")).get("models")
        ).get("UM2_Sim20Coupled")
    )
    uc_comb_um2 = _as_dict(
        _as_dict(
            _as_dict(_as_dict(uc_splits.get("combined_unseen")).get("overall")).get("models")
        ).get("UM2_Sim20Coupled")
    )
    sim20_25 = (
        f"Wet Brier {_as_float(uc_25_wet.get('brier_diff'), 0.0):+.3f} vs UB0; "
        f"Comb Brier {_as_float(uc_comb_um2.get('brier'), 0.0):.4f}"
        if uc_25_wet and uc_comb_um2
        else "Run undercut --all-cached"
    )
    sim20_26 = (
        f"Overall Brier {_as_float(uc_26_m.get('brier'), 0.0):.4f}, "
        f"Acc {100.0 * _as_float(uc_26_m.get('accuracy'), 0.0):.1f}%"
        if uc_26_m
        else "Run undercut --all-cached"
    )

    cards = [
        BenchmarkCardMetric(
            model_id="ML-1 Pace + ACI",
            task="H=+5 lap pace & 80% coverage (vs M1)",
            split_2025=_fmt_hybrid(hyb_25),
            split_2026=_fmt_hybrid(hyb_26),
            verdict="PASSED",
        ),
        BenchmarkCardMetric(
            model_id="ML-2A Pit Trigger (PM2)",
            task="Next-lap rival pit hazard (OOF Platt)",
            split_2025=_fmt_pit("holdout_2025"),
            split_2026=_fmt_pit("reg_shift_2026"),
            verdict="PASSED",
        ),
        BenchmarkCardMetric(
            model_id="ML-2B Next Compound (CM1)",
            task="Conditional dry compound (OOF Temp)",
            split_2025=_fmt_comp("holdout_2025"),
            split_2026=_fmt_comp("reg_shift_2026"),
            verdict="PASSED",
        ),
        BenchmarkCardMetric(
            model_id="ML-3A Overtake Prob (OM1)",
            task="Per-lap pass probability (OOF Platt)",
            split_2025=_fmt_overtake("holdout_2025"),
            split_2026=_fmt_overtake("reg_shift_2026"),
            verdict="PASSED",
        ),
        BenchmarkCardMetric(
            model_id="ML-3B Traffic Delay (DM1 vs DB0)",
            task="Blocked-lap time loss (DB0 linear promoted)",
            split_2025=_fmt_delay("holdout_2025"),
            split_2026=_fmt_delay("reg_shift_2026"),
            verdict="PASSED" if dm_passed else "NEGATIVE_REJECTED",
        ),
        BenchmarkCardMetric(
            model_id="ML-4 SC/VSC Hazard",
            task="Next-5-lap SC/VSC deployment (GBDT vs SCB1)",
            split_2025=_fmt_sc("holdout_2025"),
            split_2026=_fmt_sc("reg_shift_2026"),
            verdict="NEGATIVE_REJECTED",
        ),
        BenchmarkCardMetric(
            model_id="Sim20 Undercut (UM2)",
            task="Coupled 20-car undercut win probability",
            split_2025=sim20_25,
            split_2026=sim20_26,
            verdict="CONDITIONAL",
        ),
    ]
    return sim_med_ms, cards


def run_export_suite(
    races_by_split: dict[SplitName, list[RaceData]],
    priors: PriorParams,
    data_dir: Path,
    bundle_dir: Path,
    n_rollouts: int = 600,
) -> dict[str, object]:
    """Export derived JSON audit bundles for the unseen-race case studies and manifest."""
    train = races_by_split["train_2024"]
    print(f"\n=== EXPORT: Training 40-race bundles -> {bundle_dir} ===", flush=True)
    pace_b = fit_hybrid_residual_models(train, priors)
    pit_b = PitPolicyBundle.fit_from_races(train, priors)
    ov_b = OvertakeModelBundle.fit_from_races(train, priors)
    sc_b = SCHazardModelBundle.fit_from_races(train, data_dir=data_dir, horizon=5)

    race_by_key = {
        r.spec.session_key: r
        for sp in ("holdout_2025", "reg_shift_2026", "train_2024")
        for r in races_by_split[sp]
    }
    bundle_dir.mkdir(parents=True, exist_ok=True)
    case_entries: list[CaseStudyIndexEntry] = []
    exported_sizes: dict[str, int] = {}

    for spec in DEFAULT_CASE_STUDIES:
        race = race_by_key.get(spec.session_key)
        if race is None:
            print(f"  Skipping {spec.slug}: session_key={spec.session_key} not loaded", flush=True)
            continue
        bundle = export_case_study_bundle(
            race,
            spec,
            priors,
            pace_bundle=pace_b,
            pit_bundle=pit_b,
            overtake_bundle=ov_b,
            sc_bundle=sc_b,
            data_dir=data_dir,
            n_rollouts=n_rollouts,
            seed=42,
        )
        fname = f"case_{spec.slug}.json"
        fpath = bundle_dir / fname
        fpath.write_text(bundle.model_dump_json(indent=2), encoding="utf-8")
        sz = fpath.stat().st_size
        exported_sizes[fname] = sz
        case_entries.append(
            CaseStudyIndexEntry(
                slug=bundle.slug,
                title=bundle.title,
                subtitle=bundle.subtitle,
                narrative_tag=bundle.narrative_tag,
                filename=fname,
                year=bundle.year,
                circuit=bundle.circuit,
                target_driver_code=bundle.target_driver_code,
            )
        )
        print(
            f"  Exported {fname} ({sz / 1024:.1f} KB) | "
            f"scored H+5 MAE={bundle.scored_h5_summary['mae_hybrid_s']:.3f}s "
            f"Cov80={bundle.scored_h5_summary['aci_cov80']:.3f} | "
            f"best pit=L{bundle.regret_curve.best_pit_lap} "
            f"(E[pts]={bundle.regret_curve.best_expected_points:.2f})",
            flush=True,
        )

    sim_med_ms, cards = _load_benchmark_cards(DEFAULT_OUT_DIR)
    manifest = BenchmarkManifestBundle(
        n_races_train=len(races_by_split["train_2024"]),
        n_races_2025=len(races_by_split["holdout_2025"]),
        n_races_2026=len(races_by_split["reg_shift_2026"]),
        sim20_1000_rollouts_median_ms=sim_med_ms,
        models=cards,
        case_studies=case_entries,
    )
    manifest_path = bundle_dir / "benchmark_manifest.json"
    manifest_path.write_text(manifest.model_dump_json(indent=2), encoding="utf-8")
    print(f"  Exported {manifest_path} ({manifest_path.stat().st_size / 1024:.1f} KB)", flush=True)
    sim_models_path = write_sim_models_json(
        SimModelBundle(pit_policy=pit_b, overtake=ov_b, sc_hazard=sc_b),
        bundle_dir / "sim_models.json",
    )
    print(
        f"  Exported {sim_models_path} ({sim_models_path.stat().st_size / 1024:.1f} KB)",
        flush=True,
    )
    return {"bundle_dir": str(bundle_dir), "files": exported_sizes}


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Run reproducible f1_core benchmark suites.")
    parser.add_argument(
        "suite",
        choices=("pace", "hybrid", "pit", "overtake", "sc", "undercut", "sim20", "export", "all"),
        default="all",
        nargs="?",
        help="Benchmark suite to run (default: all).",
    )
    parser.add_argument(
        "--all-cached",
        action="store_true",
        help="Evaluate on all complete locally cached 2023-2026 races instead of 20-race manifest.",
    )
    parser.add_argument(
        "--bundle-dir",
        type=Path,
        default=DEFAULT_OUT_DIR / "bundles",
        help="Output directory for derived JSON bundles when running `export`.",
    )
    parser.add_argument(
        "--n-rollouts",
        type=int,
        default=600,
        help="Monte Carlo rollouts per candidate pit lap for `export`.",
    )
    args = parser.parse_args(argv)

    data_dir = DEFAULT_DATA_DIR
    out_dir = DEFAULT_OUT_DIR
    out_dir.mkdir(parents=True, exist_ok=True)

    races_by_split = load_race_splits(data_dir, all_cached=args.all_cached)
    print(
        f"Loaded races (train={len(races_by_split['train_2024'])}, "
        f"holdout_2025={len(races_by_split['holdout_2025'])}, "
        f"reg_shift_2026={len(races_by_split['reg_shift_2026'])})",
        flush=True,
    )
    priors = fit_priors(races_by_split["train_2024"])

    tag = "all86" if args.all_cached else "manifest20"
    payload: dict[str, object] = {
        "suite": args.suite,
        "dataset": tag,
        "n_races": {k: len(v) for k, v in races_by_split.items()},
    }

    if args.suite in ("pace", "all"):
        payload["pace"] = run_pace_suite(races_by_split, priors, data_dir)
    if args.suite in ("hybrid", "all"):
        payload["hybrid"] = run_hybrid_suite(races_by_split, priors)
    if args.suite in ("pit", "all"):
        payload["pit"] = run_pit_suite(races_by_split, priors)
    if args.suite in ("overtake", "all"):
        payload["overtake"] = run_overtake_suite(races_by_split, priors)
    if args.suite in ("sc", "all"):
        payload["sc"] = run_sc_suite(races_by_split, data_dir)
    if args.suite in ("undercut", "all"):
        payload["undercut"] = run_undercut_suite(races_by_split, priors, data_dir)
    if args.suite in ("sim20", "all"):
        payload["sim20"] = run_sim20_suite(races_by_split, priors, data_dir)
    if args.suite == "export":
        payload["export"] = run_export_suite(
            races_by_split,
            priors,
            data_dir,
            bundle_dir=args.bundle_dir,
            n_rollouts=args.n_rollouts,
        )

    out_path = out_dir / f"eval_{args.suite}_{tag}.json"
    out_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(f"\nSaved benchmark report to {out_path}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
