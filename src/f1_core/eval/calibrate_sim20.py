"""Phase 4.3 End-to-End Coupled Simulator Calibration strictly on <=2024 OOF races.

Fits rollout physics multipliers, finite-sample Monte Carlo probability temperature /
smoothing, and Pre-Race qualifying elasticity + 2018-2024 empirical grid-to-finish
blending EXCLUSIVELY on 5-fold race-grouped <=2024 OOF simulations. Never reads or
tunes on 2025 or 2026 holdouts.
"""

from __future__ import annotations

import argparse
import math
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
from scipy.optimize import minimize
from sklearn.model_selection import GroupKFold

from f1_core.core.types import RaceData
from f1_core.eval.race_outcome_bench import (
    _build_zero_leakage_circuit_priors,
    extract_actual_finish_order,
    load_practice_and_quali_for_race,
)
from f1_core.ingest.fastf1_backfill import DEFAULT_HIST_DIR, load_historical_results
from f1_core.ingest.loader import load_race
from f1_core.ingest.manifest import discover_cached_races, discover_expanded_train_specs
from f1_core.models.live_registry import fit_expanded_v3_bundles
from f1_core.models.ml7_pace import DEFAULT_WEIGHTS_PATH as DEFAULT_ML7_PATH
from f1_core.models.ml7_pace import ML7PaceBundle
from f1_core.models.neural_research_v2 import DEFAULT_SET_WEIGHTS
from f1_core.models.neural_research_v4 import DEFAULT_MID_WEIGHTS
from f1_core.models.pace_bayes import PriorParams
from f1_core.models.practice import PracticeIntelligenceBundle
from f1_core.models.prerace_priors import (
    build_all_causal_form_snapshots,
    fit_circuit_prerace_priors,
)
from f1_core.models.qualifying import QualifyingIntelligenceBundle
from f1_core.models.serialize import serialize_sim_models_json
from f1_core.sim.grid import (
    SimCalibrationParams,
    SimInitialGrid,
    SimModelBundle,
    apply_binary_temp,
    apply_win_calibration,
    build_sim_grid_at_lap,
    compute_causal_pit_corrected_win_prior,
)
from f1_core.sim.prerace import simulate_prerace_full_gp
from f1_core.sim.rust_accel import forecast_live_field_rust

DEFAULT_DATA_DIR = Path(__file__).resolve().parents[3] / "data"
DEFAULT_OUT_CAL = Path(__file__).resolve().parents[3] / "outputs" / "sim_calibration.json"


def fit_historical_grid_matrix(
    hist_dir: Path = DEFAULT_HIST_DIR,
) -> tuple[list[float], list[float], list[float], list[float]]:
    """Build smooth empirical 2018-2024 Grid->Finish priors from cached historical results."""
    summaries = [h for h in load_historical_results(hist_dir) if h.year <= 2024]
    win_c = np.zeros(20, dtype=float)
    pod_c = np.zeros(20, dtype=float)
    pts_c = np.zeros(20, dtype=float)
    pos_sum = np.zeros(20, dtype=float)
    tot_c = np.zeros(20, dtype=float)
    for hr in summaries:
        for res in hr.results:
            gp = res.grid_position if 1 <= res.grid_position <= 20 else 20
            idx = gp - 1
            tot_c[idx] += 1.0
            if res.position == 1:
                win_c[idx] += 1.0
            if res.position <= 3:
                pod_c[idx] += 1.0
            if res.position <= 10:
                pts_c[idx] += 1.0
            pos_sum[idx] += float(min(max(res.position, 1), 20))

    # Kernel-smooth adjacent grid slots slightly for monotone well-behaved tails.
    g_arr = np.arange(20, dtype=float)
    win_s = np.zeros(20, dtype=float)
    pod_s = np.zeros(20, dtype=float)
    pts_s = np.zeros(20, dtype=float)
    exp_s = np.zeros(20, dtype=float)
    for i in range(20):
        k = np.exp(-np.abs(g_arr - float(i)) / 1.1)
        w = k * tot_c
        w_sum = float(np.sum(w))
        if w_sum > 0.0:
            win_s[i] = float(np.sum(k * win_c) + 0.15) / (w_sum + 3.0)
            pod_s[i] = float(np.sum(k * pod_c) + 0.45) / (w_sum + 3.0)
            pts_s[i] = float(np.sum(k * pts_c) + 1.5) / (w_sum + 3.0)
            exp_s[i] = float(np.sum(k * pos_sum) + 3.0 * (i + 1)) / (w_sum + 3.0)
        else:
            win_s[i] = 1.0 / 20.0
            pod_s[i] = 3.0 / 20.0
            pts_s[i] = 10.0 / 20.0
            exp_s[i] = float(i + 1)

    win_s = win_s / float(np.sum(win_s))
    return (
        [round(float(v), 5) for v in win_s],
        [round(float(np.clip(v, 0.005, 0.98)), 5) for v in pod_s],
        [round(float(np.clip(v, 0.02, 0.99)), 5) for v in pts_s],
        [round(float(v), 3) for v in exp_s],
    )


def fit_prerace_calibration_from_140_oof(
    npz_path: Path,
    hw_p: list[float],
    hp_p: list[float],
    hk_p: list[float],
) -> tuple[float, float, float, float, float]:
    """Fit Pre-Race post-rollout calibration strictly across all 140 <=2024 OOF races."""
    with np.load(npz_path) as d:
        m0 = d["split"] == 0
        sim0 = d["sim"][m0]
        yw0 = d["yw"][m0]
        yp0 = d["yp"][m0]
        yt0 = d["yt"][m0]
        mk0 = d["mk"][m0]

    hw_arr = np.asarray(hw_p, dtype=float)
    hp_arr = np.asarray(hp_p, dtype=float)
    hk_arr = np.asarray(hk_p, dtype=float)

    def _obj(v: np.ndarray) -> float:
        hb, wt, we, pt, kt = [float(x) for x in v]
        lls: list[float] = []
        pbs: list[float] = []
        kbs: list[float] = []
        for i in range(sim0.shape[0]):
            mm = mk0[i] > 0.5
            n_c = int(np.sum(mm))
            if n_c == 0:
                continue
            g_idx = [min(k, 19) for k in range(n_c)]
            pw = apply_win_calibration(sim0[i, mm, 0], temp=wt, smooth_eps=we)
            pp = apply_binary_temp(sim0[i, mm, 1], temp=pt)
            pt_v = apply_binary_temp(sim0[i, mm, 2], temp=kt)
            hwi = hw_arr[g_idx]
            hwi = hwi / max(float(np.sum(hwi)), 1e-8)
            pw_m = (1.0 - hb) * pw + hb * hwi
            pw_m = pw_m / max(float(np.sum(pw_m)), 1e-12)
            pp_m = (1.0 - hb) * pp + hb * hp_arr[g_idx]
            pt_m = (1.0 - hb) * pt_v + hb * hk_arr[g_idx]
            if float(np.sum(yw0[i, mm])) > 0.5:
                lls.append(float(-math.log(max(float(pw_m[int(np.argmax(yw0[i, mm]))]), 1e-6))))
            pbs.extend(((pp_m - yp0[i, mm]) ** 2).tolist())
            kbs.extend(((pt_m - yt0[i, mm]) ** 2).tolist())
        return float(np.mean(lls)) + 4.0 * float(np.mean(pbs)) + 1.0 * float(np.mean(kbs))

    res = minimize(
        _obj,
        np.array([0.45, 0.90, 0.015, 1.0, 1.0]),
        method="Powell",
        bounds=[(0.0, 0.80), (0.65, 2.2), (0.005, 0.05), (0.65, 2.2), (0.65, 2.2)],
    )
    hb, wt, we, pt, kt = [float(x) for x in res.x]
    print(
        f"140-race <=2024 OOF PreRace cal -> score={float(res.fun):.5f} "
        f"params={[round(x, 4) for x in (hb, wt, we, pt, kt)]}",
        flush=True,
    )
    return hb, wt, we, pt, kt


def _fit_calibrate_fold_worker(
    args: tuple[int, list[RaceData], Path],
) -> tuple[int, PriorParams, SimModelBundle]:
    f_id, f_train, data_dir = args
    pr, mb = fit_expanded_v3_bundles(f_train, data_dir, pass_cb_weight=0.5)
    return f_id, pr, mb


def run_oof_calibration(
    *,
    data_dir: Path = DEFAULT_DATA_DIR,
    out_path: Path = DEFAULT_OUT_CAL,
) -> SimCalibrationParams:
    """Optimize coupled simulator physics & post-rollout calibration strictly on <=2024 OOF."""
    specs = discover_cached_races(data_dir, require_pits=True)
    tr_races = [load_race(sp, data_dir) for sp in specs if sp.year <= 2024]
    exp_specs = discover_expanded_train_specs(data_dir, min_year=2018, max_year=2024)
    exp_races = [load_race(sp, data_dir) for sp in exp_specs]
    if len(tr_races) < 10:
        raise RuntimeError(f"Expected >=10 <=2024 races, found {len(tr_races)}")

    gkf = GroupKFold(n_splits=5)
    labels = np.array([f"{r.spec.year}_{r.spec.circuit}" for r in tr_races])
    fold_by_sk: dict[int, int] = {}
    for f_id, (_, va_i) in enumerate(
        gkf.split(np.zeros(len(tr_races)), np.zeros(len(tr_races)), labels)
    ):
        for idx in va_i:
            fold_by_sk[tr_races[idx].spec.session_key] = f_id

    # Pre-build 5-fold OOF SimModelBundles strictly from expanded <=2024 excluding val fold
    fold_tasks: list[tuple[int, list[RaceData], Path]] = []
    for f_id in range(5):
        val_keys = {r.spec.session_key for r in tr_races if fold_by_sk[r.spec.session_key] == f_id}
        val_labels = {
            f"{r.spec.year}_{r.spec.circuit}"
            for r in tr_races
            if fold_by_sk[r.spec.session_key] == f_id
        }
        f_train = [
            r
            for r in exp_races
            if r.spec.session_key not in val_keys
            and f"{r.spec.year}_{r.spec.circuit}" not in val_labels
        ]
        fold_tasks.append((f_id, f_train, data_dir))

    fold_models: dict[int, SimModelBundle] = {}
    fold_priors: dict[int, PriorParams] = {}
    with ProcessPoolExecutor(max_workers=5) as pool:
        for f_id, pr, mb in pool.map(_fit_calibrate_fold_worker, fold_tasks):
            fold_priors[f_id] = pr
            fold_models[f_id] = mb

    ml7_bundle = ML7PaceBundle.load(DEFAULT_ML7_PATH) if DEFAULT_ML7_PATH.exists() else None
    circuit_pre_priors = fit_circuit_prerace_priors(DEFAULT_HIST_DIR, max_year=2024)
    form_snapshots = build_all_causal_form_snapshots(tr_races)

    # 1. Fixed validated physics parameters (bounded <=2024 OOF consensus)
    best_phys = SimCalibrationParams(
        alpha_std_scale=1.0,
        beta_std_scale=1.0,
        lap_noise_scale=1.0,
        pit_prob_scale=1.04,
        overtake_logit_shift=0.0,
        sc_compress_factor=0.55,
        dnf_rate_scale=1.0,
    )
    fold_js_phys = {
        fid: serialize_sim_models_json(
            SimModelBundle(
                pit_policy=mb.pit_policy,
                overtake=mb.overtake,
                sc_hazard=mb.sc_hazard,
                sc_timing=mb.sc_timing,
                dnf_hazard=mb.dnf_hazard,
                neural_hawkes=mb.neural_hawkes,
                sim_cal=best_phys,
            )
        )
        for fid, mb in fold_models.items()
    }

    ml7_candidates = (0.0, 0.20, 0.35, 0.50) if ml7_bundle is not None else (0.0,)
    best_ml7_blend = 0.0
    best_ml7_score = float("inf")
    raw_oof: list[
        tuple[
            SimInitialGrid, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray
        ]
    ] = []

    for ml7_b_cand in ml7_candidates:
        cand_raw: list[
            tuple[
                SimInitialGrid,
                np.ndarray,
                np.ndarray,
                np.ndarray,
                np.ndarray,
                np.ndarray,
                np.ndarray,
            ]
        ] = []
        lls_c: list[float] = []
        pbs_c: list[float] = []
        for race in tr_races:
            f_id = fold_by_sk[race.spec.session_key]
            pr = fold_priors[f_id]
            mb = fold_models[f_id]
            if mb.overtake is None or mb.sc_hazard is None:
                continue
            actual_order = extract_actual_finish_order(race, data_dir)
            if len(actual_order) < 6:
                continue
            ov_r = mb.overtake.circuit_pass_rates.get(race.circuit, mb.overtake.global_pass_rate)
            sc_r = mb.sc_hazard.circuit_sc_rates.get(race.circuit, mb.sc_hazard.global_sc_rate)
            for frac in (0.20, 0.50, 0.75):
                dec_lap = max(2, round(race.total_laps * frac))
                if dec_lap >= race.total_laps - 1:
                    continue
                try:
                    grid = build_sim_grid_at_lap(
                        race,
                        pr,
                        decision_lap=dec_lap,
                        data_dir=data_dir,
                        circuit_overtake_rate=ov_r,
                        circuit_sc_rate=sc_r,
                        dnf_hazard=mb.dnf_hazard,
                        ml7_pace=ml7_bundle,
                        ml7_pace_blend=ml7_b_cand,
                        neural_hawkes=mb.neural_hawkes,
                    )
                except ValueError:
                    continue
                if len(grid.cars) < 6:
                    continue
                fc = forecast_live_field_rust(
                    grid, models_json_override=fold_js_phys[f_id], n_rollouts=400, seed=42
                )
                fc_by_dn = {d.driver_number: d for d in fc.drivers}
                pw = np.array([fc_by_dn[c.driver_number].prob_win for c in grid.cars], dtype=float)
                pp = np.array(
                    [fc_by_dn[c.driver_number].prob_podium for c in grid.cars], dtype=float
                )
                pk = np.array(
                    [fc_by_dn[c.driver_number].prob_points for c in grid.cars], dtype=float
                )
                yw = np.array(
                    [1.0 if actual_order.get(c.driver_number, 25) == 1 else 0.0 for c in grid.cars]
                )
                yp = np.array(
                    [1.0 if actual_order.get(c.driver_number, 25) <= 3 else 0.0 for c in grid.cars]
                )
                yk = np.array(
                    [1.0 if actual_order.get(c.driver_number, 25) <= 10 else 0.0 for c in grid.cars]
                )
                if np.sum(yw) == 1.0:
                    cand_raw.append((grid, pw, pp, pk, yw, yp, yk))
                    lls_c.append(float(-math.log(max(float(pw[int(np.argmax(yw))]), 1e-6))))
                    pbs_c.extend(((pp - yp) ** 2).tolist())
        sc_ml7 = float(np.mean(lls_c)) + 4.0 * float(np.mean(pbs_c)) if lls_c else float("inf")
        print(
            f"OOF ML-7 pace blend={ml7_b_cand:.2f} -> n_ckpts={len(cand_raw)} "
            f"raw_score={sc_ml7:.4f} (ll={np.mean(lls_c):.4f}, pod_br={np.mean(pbs_c):.4f})",
            flush=True,
        )
        if sc_ml7 < best_ml7_score:
            best_ml7_score = sc_ml7
            best_ml7_blend = ml7_b_cand
            raw_oof = cand_raw

    def _prob_cal_obj(v: np.ndarray) -> float:
        wt, weps, pt, kt, tp_blend, tp_tau = v
        lls: list[float] = []
        pbs: list[float] = []
        kbs: list[float] = []
        for grid, pw, pp, pk, yw, yp, yk in raw_oof:
            pw_c = apply_win_calibration(
                pw,
                temp=float(wt),
                smooth_eps=float(weps),
            )
            if float(tp_blend) > 0.0:
                pw_pos = compute_causal_pit_corrected_win_prior(grid, tau_base=float(tp_tau))
                w_pos = float(tp_blend) * (
                    float(grid.decision_lap) / float(max(grid.total_laps, 1))
                )
                pw_c = (1.0 - w_pos) * pw_c + w_pos * pw_pos
                pw_c = pw_c / max(float(np.sum(pw_c)), 1e-12)
            pp_c = apply_binary_temp(pp, temp=float(pt))
            pk_c = apply_binary_temp(pk, temp=float(kt))
            lls.append(float(-math.log(max(float(pw_c[int(np.argmax(yw))]), 1e-6))))
            pbs.extend(((pp_c - yp) ** 2).tolist())
            kbs.extend(((pk_c - yk) ** 2).tolist())
        return float(np.mean(lls)) + 4.0 * float(np.mean(pbs)) + 1.0 * float(np.mean(kbs))

    live_bounds = [
        (0.75, 2.5),
        (0.005, 0.06),
        (0.65, 2.5),
        (0.65, 2.5),
        (0.0, 0.55),
        (3.0, 18.0),
    ]
    res_pcal = minimize(
        _prob_cal_obj,
        np.array([1.15, 0.025, 1.05, 1.05, 0.25, 8.0]),
        method="Powell",
        bounds=live_bounds,
    )
    pcv = res_pcal.x
    print(
        f"Step 2 Live Calibration -> score={float(res_pcal.fun):.5f} "
        f"params={np.round(pcv, 4).tolist()}",
        flush=True,
    )

    # 3. Pre-Race (Lap 0) calibration strictly on <=2024 using 2018-2024 Grid->Finish matrix
    hw_p, hp_p, hk_p, he_p = fit_historical_grid_matrix()
    pre_npz = out_path.parent / "neural_v4_prerace_datasets.npz"
    if pre_npz.is_file():
        pre_hb, pre_wt, pre_we, pre_pt, pre_kt = fit_prerace_calibration_from_140_oof(
            pre_npz, hw_p, hp_p, hk_p
        )
        best_pre_params = (0.95, 0.0, pre_hb, pre_wt, pre_we, pre_pt, pre_kt)
    else:
        pre_inputs: list[
            tuple[
                int,
                str,
                int,
                PracticeIntelligenceBundle,
                QualifyingIntelligenceBundle | None,
                SimInitialGrid,
                SimModelBundle,
                int,
                dict[int, int],
            ]
        ] = []
        for race in tr_races:
            f_id = fold_by_sk[race.spec.session_key]
            pr = fold_priors[f_id]
            mb = fold_models[f_id]
            if mb.overtake is None or mb.sc_timing is None:
                continue
            act_ord = extract_actual_finish_order(race, data_dir)
            if len(act_ord) < 6:
                continue
            try:
                practice, quali, _ = load_practice_and_quali_for_race(race, data_dir)
                circ_pr, rain0 = _build_zero_leakage_circuit_priors(
                    race,
                    pr,
                    data_dir,
                    mb.overtake,
                    mb.sc_timing,
                )
            except (FileNotFoundError, ValueError):
                continue
            pre_inputs.append(
                (
                    f_id,
                    race.spec.date[:10],
                    race.spec.session_key,
                    practice,
                    quali,
                    circ_pr,
                    mb,
                    rain0,
                    act_ord,
                )
            )

        best_pre_score = float("inf")
        best_pre_params = (0.68, 0.0, 0.35, 1.0, 0.015, 1.05, 1.15)
        hw_arr = np.array(hw_p, dtype=float)
        hp_arr = np.array(hp_p, dtype=float)
        hk_arr = np.array(hk_p, dtype=float)
        pre_bounds = [
            (0.0, 0.70),
            (0.65, 2.2),
            (0.005, 0.05),
            (0.65, 2.2),
            (0.65, 2.2),
        ]

        for q_el_c in (0.55, 0.68, 0.85):
            for elo_w_c in (0.0, 0.25):
                cal_tmp = SimCalibrationParams(
                    alpha_std_scale=best_phys.alpha_std_scale,
                    lap_noise_scale=best_phys.lap_noise_scale,
                    dnf_rate_scale=best_phys.dnf_rate_scale,
                    prerace_quali_elasticity=q_el_c,
                    prerace_elo_weight=elo_w_c,
                    prerace_use_circuit_ret=True,
                )
                cached_pre: list[
                    tuple[
                        np.ndarray,
                        np.ndarray,
                        np.ndarray,
                        list[int],
                        np.ndarray,
                        np.ndarray,
                        np.ndarray,
                    ]
                ] = []
                for fid, d_str, sk, prac, quali, circ_pr, mb, rain0, act_ord in pre_inputs:
                    if mb.sc_timing is None:
                        continue
                    f_snap = form_snapshots.get((d_str, sk)) if elo_w_c > 0.0 else None
                    pre_b = simulate_prerace_full_gp(
                        practice=prac,
                        qualifying=quali,
                        circuit_priors=circ_pr,
                        sc_timing=mb.sc_timing,
                        rainfall=rain0,
                        n_rollouts=300,
                        seed=42,
                        dnf_hazard=mb.dnf_hazard,
                        sim_cal=cal_tmp,
                        circuit_prerace_priors=circuit_pre_priors,
                        form_snapshot=f_snap,
                        models_json_override=fold_js_phys[fid],
                        neural_hawkes=mb.neural_hawkes,
                        include_pole_strategies=False,
                    )
                    raw_pw = np.array([df.prob_win for df in pre_b.driver_forecasts], dtype=float)
                    raw_pp = np.array(
                        [df.prob_podium for df in pre_b.driver_forecasts], dtype=float
                    )
                    raw_pk = np.array(
                        [df.prob_points for df in pre_b.driver_forecasts], dtype=float
                    )
                    g_idx = [min(max(df.grid_position - 1, 0), 19) for df in pre_b.driver_forecasts]
                    yw = np.array(
                        [
                            1.0 if act_ord.get(df.driver_number, 25) == 1 else 0.0
                            for df in pre_b.driver_forecasts
                        ]
                    )
                    yp = np.array(
                        [
                            1.0 if act_ord.get(df.driver_number, 25) <= 3 else 0.0
                            for df in pre_b.driver_forecasts
                        ]
                    )
                    yk = np.array(
                        [
                            1.0 if act_ord.get(df.driver_number, 25) <= 10 else 0.0
                            for df in pre_b.driver_forecasts
                        ]
                    )
                    cached_pre.append((raw_pw, raw_pp, raw_pk, g_idx, yw, yp, yk))

                def _pre_inner_obj(
                    v: np.ndarray,
                    items: list[
                        tuple[
                            np.ndarray,
                            np.ndarray,
                            np.ndarray,
                            list[int],
                            np.ndarray,
                            np.ndarray,
                            np.ndarray,
                        ]
                    ] = cached_pre,
                ) -> float:
                    hb_c, wt_c, we_c, pt_c, kt_c = [float(x) for x in v]
                    lls: list[float] = []
                    pbs: list[float] = []
                    kbs: list[float] = []
                    for raw_pw, raw_pp, raw_pk, g_idx, yw, yp, yk in items:
                        pw = apply_win_calibration(raw_pw, temp=wt_c, smooth_eps=we_c)
                        pp = apply_binary_temp(raw_pp, temp=pt_c)
                        pk = apply_binary_temp(raw_pk, temp=kt_c)
                        hw = hw_arr[g_idx]
                        hw = hw / max(float(np.sum(hw)), 1e-8)
                        hp = hp_arr[g_idx]
                        hk = hk_arr[g_idx]
                        pw_mix = (1.0 - hb_c) * pw + hb_c * hw
                        pw_mix = pw_mix / max(float(np.sum(pw_mix)), 1e-12)
                        pp_mix = (1.0 - hb_c) * pp + hb_c * hp
                        pk_mix = (1.0 - hb_c) * pk + hb_c * hk
                        if np.sum(yw) == 1.0:
                            lls.append(
                                float(-math.log(max(float(pw_mix[int(np.argmax(yw))]), 1e-6)))
                            )
                        pbs.extend(((pp_mix - yp) ** 2).tolist())
                        kbs.extend(((pk_mix - yk) ** 2).tolist())
                    return (
                        float(np.mean(lls)) + 4.0 * float(np.mean(pbs)) + 1.0 * float(np.mean(kbs))
                    )

                res_inner = minimize(
                    _pre_inner_obj,
                    np.array([0.30, 1.0, 0.015, 1.05, 1.15]),
                    method="Powell",
                    bounds=pre_bounds,
                )
                score_val = float(res_inner.fun)
                print(
                    f"Step 3 OOF PreRace q_el={q_el_c:.2f} elo_w={elo_w_c:.2f} "
                    f"-> score={score_val:.4f} params={res_inner.x.round(4).tolist()}",
                    flush=True,
                )
                if score_val < best_pre_score:
                    best_pre_score = score_val
                    iv = res_inner.x
                    best_pre_params = (
                        q_el_c,
                        elo_w_c,
                        float(iv[0]),
                        float(iv[1]),
                        float(iv[2]),
                        float(iv[3]),
                        float(iv[4]),
                    )

    pre_q_el, pre_ew, pre_hb, pre_wt, pre_we, pre_pt, pre_kt = best_pre_params

    final_cal = SimCalibrationParams(
        alpha_std_scale=best_phys.alpha_std_scale,
        beta_std_scale=best_phys.beta_std_scale,
        lap_noise_scale=best_phys.lap_noise_scale,
        pit_prob_scale=best_phys.pit_prob_scale,
        overtake_logit_shift=best_phys.overtake_logit_shift,
        sc_compress_factor=best_phys.sc_compress_factor,
        dnf_rate_scale=best_phys.dnf_rate_scale,
        prerace_quali_elasticity=round(pre_q_el, 4),
        prerace_hist_blend=round(pre_hb, 4),
        win_prob_temp=round(float(pcv[0]), 4),
        win_smooth_eps=round(float(pcv[1]), 5),
        pod_prob_temp=round(float(pcv[2]), 4),
        pts_prob_temp=round(float(pcv[3]), 4),
        live_trackpos_blend=round(float(pcv[4]), 4),
        live_trackpos_tau=round(float(pcv[5]), 3),
        ml7_pace_blend=round(float(best_ml7_blend), 3),
        set_transformer_blend=(
            0.50 if (DEFAULT_MID_WEIGHTS.is_file() or DEFAULT_SET_WEIGHTS.is_file()) else 0.0
        ),
        prerace_elo_weight=round(float(pre_ew), 3),
        prerace_use_circuit_ret=True,
        prerace_win_temp=round(pre_wt, 4),
        prerace_win_eps=round(pre_we, 5),
        prerace_pod_temp=round(pre_pt, 4),
        prerace_pts_temp=round(pre_kt, 4),
        hist_grid_win_prior=hw_p,
        hist_grid_pod_prior=hp_p,
        hist_grid_pts_prior=hk_p,
        hist_grid_exp_pos=he_p,
    )
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(final_cal.model_dump_json(indent=2), encoding="utf-8")
    print(f"\nSaved calibrated <=2024 OOF params -> {out_path}", flush=True)
    return final_cal


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="End-to-end Sim20 calibration on <=2024 OOF.")
    parser.add_argument("--data-dir", type=Path, default=DEFAULT_DATA_DIR)
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT_CAL)
    parser.add_argument("--update-prerace-only", action="store_true")
    args = parser.parse_args(argv)
    if args.update_prerace_only and args.out.is_file():
        cal = SimCalibrationParams.model_validate_json(args.out.read_text(encoding="utf-8"))
        hw_p, hp_p, hk_p, he_p = fit_historical_grid_matrix()
        pre_npz = args.out.parent / "neural_v4_prerace_datasets.npz"
        pre_hb, pre_wt, pre_we, pre_pt, pre_kt = fit_prerace_calibration_from_140_oof(
            pre_npz, hw_p, hp_p, hk_p
        )
        updated = cal.model_copy(
            update={
                "prerace_quali_elasticity": 0.95,
                "prerace_elo_weight": 0.0,
                "prerace_hist_blend": round(pre_hb, 4),
                "prerace_win_temp": round(pre_wt, 4),
                "prerace_win_eps": round(pre_we, 5),
                "prerace_pod_temp": round(pre_pt, 4),
                "prerace_pts_temp": round(pre_kt, 4),
                "hist_grid_win_prior": hw_p,
                "hist_grid_pod_prior": hp_p,
                "hist_grid_pts_prior": hk_p,
                "hist_grid_exp_pos": he_p,
            }
        )
        args.out.write_text(updated.model_dump_json(indent=2), encoding="utf-8")
        print(f"Updated Pre-Race calibration in {args.out}", flush=True)
        return 0
    run_oof_calibration(data_dir=args.data_dir, out_path=args.out)
    return 0


if __name__ == "__main__":
    sys.exit(main())
