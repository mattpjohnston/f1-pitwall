"""v4 RX 6800 XT GPU Pairwise-Relational Set-Transformers + Pre-Race & Mid-Race Meta-Ensembles.

Strictly zero-leakage training & selection:
- All 5-fold GroupKFold OOF dataset generation, architecture comparison
  (`EvoPairwiseSetTransformerV4` vs `DeepSetsPairwiseNet` vs `FieldRankGBDT`), and meta-stacker
  calibration run exclusively inside the 142 <=2024 historical + OpenF1 training races.
- Exports zero-dependency pure-NumPy inference weights (`outputs/set_transformer_v4_weights.npz`,
  `outputs/prerace_set_transformer_v4_weights.npz`) + optional OOF GBDT bundles and meta weights.
"""

from __future__ import annotations

import argparse
import importlib
import json
import math
import os
import pickle
import sys
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Any, cast

import numpy as np
from scipy.special import erf
from scipy.stats import spearmanr
from sklearn.model_selection import GroupKFold

if TYPE_CHECKING:
    from f1_core.core.types import LapRecord, RaceData
    from f1_core.models.ml7_pace import ML7PaceBundle
    from f1_core.models.pace_bayes import PriorParams
    from f1_core.models.practice import PracticeIntelligenceBundle
    from f1_core.models.prerace_priors import CircuitPreRacePriors
    from f1_core.models.qualifying import QualifyingIntelligenceBundle
    from f1_core.models.sc_timing import NeuralHawkesBundle, SCTimingModelBundle
    from f1_core.sim.grid import LiveRaceFieldForecast, SimInitialGrid
    from f1_core.sim.prerace import PreRaceSimulationBundle

ROOT_DIR = Path(__file__).resolve().parents[3]
DEFAULT_DATA_DIR = ROOT_DIR / "data"
DEFAULT_HIST_DIR = DEFAULT_DATA_DIR / "historical_races"
DEFAULT_ML7_PATH = ROOT_DIR / "outputs" / "ml7_pace_weights.npz"
DEFAULT_MID_NPZ = ROOT_DIR / "outputs" / "neural_v4_midrace_datasets.npz"
DEFAULT_PRE_NPZ = ROOT_DIR / "outputs" / "neural_v4_prerace_datasets.npz"
DEFAULT_MID_WEIGHTS = ROOT_DIR / "outputs" / "set_transformer_v4_weights.npz"
DEFAULT_PRE_WEIGHTS = ROOT_DIR / "outputs" / "prerace_set_transformer_v4_weights.npz"
DEFAULT_MID_GBDT_PKL = ROOT_DIR / "outputs" / "midrace_gbdt_v4.pkl"
DEFAULT_PRE_GBDT_PKL = ROOT_DIR / "outputs" / "prerace_gbdt_v4.pkl"
DEFAULT_META_JSON = ROOT_DIR / "outputs" / "meta_stacker_v4.json"
DEFAULT_REPORT_PATH = ROOT_DIR / "outputs" / "eval_neural_research_v4.json"

MAX_CARS = 22
MID_NODE_DIM = 42
MID_EDGE_DIM = 8
PRE_NODE_DIM = 26
PRE_EDGE_DIM = 6
MID_CHECKPOINTS: tuple[float, ...] = (
    0.12,
    0.20,
    0.28,
    0.36,
    0.44,
    0.52,
    0.60,
    0.68,
    0.76,
    0.84,
)


def _make_recency_weights(races: list[RaceData], lam: float) -> dict[int, float]:
    return {r.spec.session_key: float(math.exp(-lam * max(0, 2024 - r.spec.year))) for r in races}


def _silu_np(x: np.ndarray) -> np.ndarray:
    return x / (1.0 + np.exp(-np.clip(x, -30.0, 30.0)))


def _gelu_np(x: np.ndarray) -> np.ndarray:
    return 0.5 * x * (1.0 + erf(x / math.sqrt(2.0)))


def _sigmoid_np(x: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-np.clip(x, -30.0, 30.0)))


def _layernorm_np(x: np.ndarray, w: np.ndarray, b: np.ndarray, eps: float = 1e-5) -> np.ndarray:
    mu = np.mean(x, axis=-1, keepdims=True)
    var = np.mean((x - mu) ** 2, axis=-1, keepdims=True)
    return ((x - mu) / np.sqrt(var + eps)) * w + b


def _project_logit_sum(vals: list[float], target_sum: float) -> list[float]:
    if not vals:
        return []
    tgt = min(float(target_sum), float(len(vals)) - 1e-4)
    arr = np.clip(np.asarray(vals, dtype=float), 1e-6, 1.0 - 1e-6)
    logits = np.log(arr / (1.0 - arr))
    lo, hi = -25.0, 25.0
    for _ in range(40):
        mid = 0.5 * (lo + hi)
        s_val = float(np.sum(1.0 / (1.0 + np.exp(-np.clip(logits + mid, -30.0, 30.0)))))
        if s_val < tgt:
            lo = mid
        else:
            hi = mid
    out = 1.0 / (1.0 + np.exp(-np.clip(logits + 0.5 * (lo + hi), -30.0, 30.0)))
    return [float(v) for v in out]


def _compound_one_hot(comp: str) -> tuple[float, float, float, float]:
    c = comp.upper()
    return (
        1.0 if c == "SOFT" else 0.0,
        1.0 if c == "MEDIUM" else 0.0,
        1.0 if c == "HARD" else 0.0,
        1.0 if c in ("INTERMEDIATE", "WET") else 0.0,
    )


def _compound_idx_for_viable(comp: str) -> int:
    c = comp.upper()
    if c == "SOFT":
        return 0
    if c == "MEDIUM":
        return 1
    return 2


def extract_quali_weekend_telemetry(race_dir: Path | None) -> dict[str, Any]:
    """Load strictly causal Qualifying sector deltas, speed traps, Q1->Q3 gain, & raw rank."""
    if race_dir is None or not race_dir.is_dir():
        return {}
    from f1_core.ingest.schemas import load_laps_json

    qlaps_p = race_dir / "quali_laps.json"
    if not qlaps_p.is_file() or qlaps_p.stat().st_size <= 2:
        return {}
    laps = load_laps_json(qlaps_p)
    best_by_drv: dict[
        int, tuple[float, float | None, float | None, float | None, float | None]
    ] = {}
    q1_by_drv: dict[int, list[float]] = {}
    st_by_drv: dict[int, list[float]] = {}
    for lp in laps:
        if lp.lap_duration is None or lp.is_pit_out_lap or not (55.0 <= lp.lap_duration <= 150.0):
            continue
        dn = lp.driver_number
        q1_by_drv.setdefault(dn, []).append(float(lp.lap_duration))
        if lp.st_speed is not None and 180.0 <= lp.st_speed <= 380.0:
            st_by_drv.setdefault(dn, []).append(float(lp.st_speed))
        prev = best_by_drv.get(dn)
        if prev is None or float(lp.lap_duration) < prev[0]:
            best_by_drv[dn] = (
                float(lp.lap_duration),
                float(lp.duration_sector_1) if lp.duration_sector_1 is not None else None,
                float(lp.duration_sector_2) if lp.duration_sector_2 is not None else None,
                float(lp.duration_sector_3) if lp.duration_sector_3 is not None else None,
                float(lp.st_speed) if lp.st_speed is not None else None,
            )
    if len(best_by_drv) < 5:
        return {}

    ranked = sorted(best_by_drv.items(), key=lambda kv: kv[1][0])
    pole_t = ranked[0][1][0]
    med_t = float(np.median([v[0] for v in best_by_drv.values()]))
    s1_vals = [v[1] for v in best_by_drv.values() if v[1] is not None and 8.0 <= v[1] <= 80.0]
    s2_vals = [v[2] for v in best_by_drv.values() if v[2] is not None and 8.0 <= v[2] <= 80.0]
    s3_vals = [v[3] for v in best_by_drv.values() if v[3] is not None and 8.0 <= v[3] <= 80.0]
    s1_min = min(s1_vals) if s1_vals else None
    s2_min = min(s2_vals) if s2_vals else None
    s3_min = min(s3_vals) if s3_vals else None
    st_med = float(np.median([max(vs) for vs in st_by_drv.values()])) if st_by_drv else 318.0

    quali_rank: dict[int, int] = {}
    quali_gap_pole: dict[int, float] = {}
    quali_gap_med: dict[int, float] = {}
    s1_delta: dict[int, float] = {}
    s2_delta: dict[int, float] = {}
    s3_delta: dict[int, float] = {}
    st_delta: dict[int, float] = {}
    q_prog: dict[int, float] = {}

    for rk, (dn, row) in enumerate(ranked, start=1):
        lap_t, s1, s2, s3, _st = row
        quali_rank[dn] = rk
        quali_gap_pole[dn] = float(np.clip(lap_t - pole_t, 0.0, 6.0))
        quali_gap_med[dn] = float(np.clip(lap_t - med_t, -2.5, 4.0))
        all_laps = q1_by_drv.get(dn, [lap_t])
        q_prog[dn] = float(np.clip(max(all_laps) - lap_t, 0.0, 4.0)) if len(all_laps) >= 2 else 0.0
        s1_delta[dn] = (
            float(np.clip(s1 - s1_min, -0.5, 2.5))
            if (s1 is not None and s1_min is not None)
            else 0.0
        )
        s2_delta[dn] = (
            float(np.clip(s2 - s2_min, -0.5, 2.5))
            if (s2 is not None and s2_min is not None)
            else 0.0
        )
        s3_delta[dn] = (
            float(np.clip(s3 - s3_min, -0.5, 2.5))
            if (s3 is not None and s3_min is not None)
            else 0.0
        )
        st_max = max(st_by_drv[dn]) if dn in st_by_drv else st_med
        st_delta[dn] = float(np.clip((st_max - st_med) / 10.0, -2.5, 2.5))

    # Optional FP1 / FP3 median best pace deltas
    fp_best: dict[str, dict[int, float]] = {}
    for sess in ("fp1_laps.json", "fp3_laps.json"):
        sp = race_dir / sess
        if sp.is_file() and sp.stat().st_size > 2:
            bmap: dict[int, float] = {}
            for flp in load_laps_json(sp):
                if (
                    flp.lap_duration is None
                    or flp.is_pit_out_lap
                    or not (55.0 <= flp.lap_duration <= 150.0)
                ):
                    continue
                if flp.driver_number not in bmap or flp.lap_duration < bmap[flp.driver_number]:
                    bmap[flp.driver_number] = float(flp.lap_duration)
            if len(bmap) >= 6:
                fmed = float(np.median(list(bmap.values())))
                fp_best[sess] = {d: float(np.clip(v - fmed, -3.0, 4.0)) for d, v in bmap.items()}

    return {
        "quali_rank": quali_rank,
        "quali_gap_pole": quali_gap_pole,
        "quali_gap_med": quali_gap_med,
        "s1_delta": s1_delta,
        "s2_delta": s2_delta,
        "s3_delta": s3_delta,
        "st_delta": st_delta,
        "q_prog": q_prog,
        "has_sectors": 1.0
        if (s1_min is not None and s2_min is not None and s3_min is not None)
        else 0.0,
        "fp1_delta": fp_best.get("fp1_laps.json", {}),
        "fp3_delta": fp_best.get("fp3_laps.json", {}),
    }


def _compute_causal_lap_trajectories(
    laps: list[LapRecord],
    decision_lap: int,
) -> dict[int, tuple[float, float, float, float, float]]:
    """Compute strictly causal trajectory deltas per driver using only laps <= decision_lap."""
    by_lap_pos: dict[int, dict[int, float]] = {}
    by_drv_clean: dict[int, list[tuple[int, float]]] = {}
    by_drv_finish: dict[int, dict[int, float]] = {}
    for lp in laps:
        if lp.lap_number > decision_lap:
            continue
        by_lap_pos.setdefault(lp.lap_number, {})[lp.driver_number] = lp.finish_ts
        by_drv_finish.setdefault(lp.driver_number, {})[lp.lap_number] = lp.finish_ts
        if lp.is_clean and 45.0 <= lp.lap_duration <= 180.0:
            by_drv_clean.setdefault(lp.driver_number, []).append((lp.lap_number, lp.lap_duration))

    # Field reference median pace on recent clean laps
    last3_by_drv: dict[int, float] = {}
    last5_by_drv: dict[int, float] = {}
    for dn, items in by_drv_clean.items():
        items.sort()
        last3_by_drv[dn] = float(np.mean([d for _, d in items[-3:]]))
        last5_by_drv[dn] = float(np.mean([d for _, d in items[-5:]]))
    med3 = float(np.median(list(last3_by_drv.values()))) if last3_by_drv else 90.0
    med5 = float(np.median(list(last5_by_drv.values()))) if last5_by_drv else 90.0

    # Gap-to-leader & neighbor closing rate over last 3 laps
    lap_prev = max(1, decision_lap - 3)
    cur_map = by_lap_pos.get(decision_lap, {})
    prev_map = by_lap_pos.get(lap_prev, {})
    cur_min = min(cur_map.values()) if cur_map else 0.0
    prev_min = min(prev_map.values()) if prev_map else 0.0

    cur_sorted = sorted(cur_map.items(), key=lambda kv: kv[1])
    cur_rank = {dn: idx for idx, (dn, _) in enumerate(cur_sorted)}

    out: dict[int, tuple[float, float, float, float, float]] = {}
    for dn in cur_map:
        p3 = float(np.clip(med3 - last3_by_drv[dn], -3.0, 3.0)) if dn in last3_by_drv else 0.0
        p5 = float(np.clip(med5 - last5_by_drv[dn], -3.0, 3.0)) if dn in last5_by_drv else 0.0
        g_cur = cur_map[dn] - cur_min
        g_prev = prev_map[dn] - prev_min if dn in prev_map else g_cur
        lead_close = float(np.clip((g_prev - g_cur) / 3.0, -3.0, 3.0))

        idx = cur_rank[dn]
        if idx > 0:
            ah_dn = cur_sorted[idx - 1][0]
            iv_cur = max(0.0, cur_map[dn] - cur_map[ah_dn])
            iv_prev = (
                max(0.0, prev_map[dn] - prev_map[ah_dn])
                if (dn in prev_map and ah_dn in prev_map)
                else iv_cur
            )
            ahead_close = float(np.clip((iv_prev - iv_cur) / 3.0, -3.0, 3.0))
        else:
            ahead_close = 0.0

        if idx + 1 < len(cur_sorted):
            bh_dn = cur_sorted[idx + 1][0]
            ivb_cur = max(0.0, cur_map[bh_dn] - cur_map[dn])
            ivb_prev = (
                max(0.0, prev_map[bh_dn] - prev_map[dn])
                if (dn in prev_map and bh_dn in prev_map)
                else ivb_cur
            )
            behind_close = float(np.clip((ivb_prev - ivb_cur) / 3.0, -3.0, 3.0))
        else:
            behind_close = 0.0

        out[dn] = (p3, p5, lead_close, ahead_close, behind_close)
    return out


def build_v4_midrace_snapshot(
    grid: SimInitialGrid,
    fc: LiveRaceFieldForecast,
    *,
    grid_pos_by_drv: dict[int, int] | None = None,
    quali_gaps: dict[int, float] | None = None,
    quali_telem: dict[str, Any] | None = None,
    race_laps: list[LapRecord] | None = None,
    sc_next5_prob: float | None = None,
    sc_rem_prob: float | None = None,
) -> tuple[list[int], np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Build deterministic padded [22, 42] node, [22, 22, 8] edge, [22, 5] sim arrays."""
    by_drv_fc = {d.driver_number: d for d in fc.drivers}
    cars = sorted(
        (c for c in grid.cars if c.driver_number in by_drv_fc),
        key=lambda c: by_drv_fc[c.driver_number].current_position,
    )[:MAX_CARS]

    drv_ids = [c.driver_number for c in cars]
    x_mat = np.zeros((MAX_CARS, MID_NODE_DIM), dtype=np.float32)
    e_mat = np.zeros((MAX_CARS, MAX_CARS, MID_EDGE_DIM), dtype=np.float32)
    s_mat = np.zeros((MAX_CARS, 5), dtype=np.float32)
    mk = np.zeros(MAX_CARS, dtype=np.float32)
    if not cars:
        return drv_ids, x_mat, e_mat, s_mat, mk

    paces = [c.latent_pace_s if c.latent_pace_s is not None else c.alpha_mean for c in cars]
    med_pace = float(np.median(paces))
    min_pace = float(np.min(paces))
    med_stops = float(np.median([c.stops_completed for c in cars]))
    st_med = float(np.median([c.st_speed_kph for c in cars]))

    dlap = int(grid.decision_lap)
    tlaps = max(int(grid.total_laps), 1)
    progress = float(dlap / tlaps)
    rem_laps = max(1, tlaps - dlap)
    rem_frac = float(rem_laps / 70.0)
    sc_any = float(1.0 - (1.0 - float(np.clip(grid.circuit_sc_rate, 0.005, 0.15))) ** rem_laps)
    if grid.neural_sc_lap_hazards:
        surv = 1.0
        surv5 = 1.0
        for idx_h, h_v in enumerate(grid.neural_sc_lap_hazards):
            hc = float(np.clip(h_v, 0.0, 0.9))
            surv *= 1.0 - hc
            if idx_h < 5:
                surv5 *= 1.0 - hc
        eff_sc_rem = float(sc_rem_prob if sc_rem_prob is not None else (1.0 - surv))
        eff_sc_next5 = float(sc_next5_prob if sc_next5_prob is not None else (1.0 - surv5))
    else:
        eff_sc_rem = float(sc_rem_prob if sc_rem_prob is not None else sc_any)
        eff_sc_next5 = float(
            sc_next5_prob
            if sc_next5_prob is not None
            else (
                1.0 - (1.0 - float(np.clip(grid.circuit_sc_rate, 0.005, 0.15))) ** min(5, rem_laps)
            )
        )

    pit_loss = float(grid.pit_lane_loss_s) + max(float(grid.out_lap_penalty_s), 0.0)
    vgaps_raw: list[float] = []
    needs_stop_list: list[float] = []
    for c in cars:
        d_fc = by_drv_fc[c.driver_number]
        need_s = (
            1.0
            if (
                c.stops_completed == 0
                and not c.used_wet_ever
                and grid.rainfall == 0
                and rem_laps >= 3
            )
            else 0.0
        )
        needs_stop_list.append(need_s)
        vgaps_raw.append(float(d_fc.current_gap_to_leader_s) + (pit_loss if need_s > 0.5 else 0.0))

    min_vg = min(vgaps_raw) if vgaps_raw else 0.0
    v_gaps = [max(0.0, v - min_vg) for v in vgaps_raw]
    v_order = sorted(range(len(cars)), key=lambda idx: (v_gaps[idx], idx))
    v_pos = [1] * len(cars)
    for rk_i, orig_i in enumerate(v_order, start=1):
        v_pos[orig_i] = rk_i

    team_paces: dict[str, list[float]] = {}
    team_stops: dict[str, list[float]] = {}
    for c, lp in zip(cars, paces, strict=True):
        team_paces.setdefault(c.team_name, []).append(lp)
        team_stops.setdefault(c.team_name, []).append(float(c.stops_completed))

    traj = _compute_causal_lap_trajectories(race_laps, dlap) if race_laps is not None else {}
    gp_map = grid_pos_by_drv or {}
    qg_map = quali_gaps or {}
    qt = quali_telem or {}
    s1_d = cast(dict[int, float], qt.get("s1_delta", {}))
    s2_d = cast(dict[int, float], qt.get("s2_delta", {}))
    s3_d = cast(dict[int, float], qt.get("s3_delta", {}))

    for i, c in enumerate(cars):
        d_fc = by_drv_fc[c.driver_number]
        pw = float(np.clip(d_fc.prob_win, 1e-4, 1.0 - 1e-4))
        pp = float(np.clip(d_fc.prob_podium, 1e-4, 1.0 - 1e-4))
        pt = float(np.clip(d_fc.prob_points, 1e-4, 1.0 - 1e-4))
        ep = float(np.clip(d_fc.expected_finish_pos, 1.0, 22.0))
        es = float(np.clip(d_fc.expected_stops_remaining, 0.0, 3.0))

        s_mat[i] = [pw, pp, pt, ep, es]
        cur_pos = float(d_fc.current_position)
        grid_pos = float(gp_map.get(c.driver_number, d_fc.current_position))
        gap_leader = float(d_fc.current_gap_to_leader_s)
        prev_gap = (
            0.0 if i == 0 else float(by_drv_fc[cars[i - 1].driver_number].current_gap_to_leader_s)
        )
        interval_ahead = 0.0 if i == 0 else max(0.0, gap_leader - prev_gap)
        oh_s, oh_m, oh_h, oh_w = _compound_one_hot(c.compound)
        v_lap = float(max(grid.viable_laps_dry[_compound_idx_for_viable(c.compound)], 10.0))
        lat_pace = paces[i]
        q_gap = float(qg_map.get(c.driver_number, 0.0))

        tm_ps = list(team_paces.get(c.team_name, []))
        tm_mean_p = float(np.mean(tm_ps)) if tm_ps else lat_pace
        tm_mean_s = float(np.mean(team_stops.get(c.team_name, [float(c.stops_completed)])))
        tm_pace_delta = float(np.clip(2.0 * (lat_pace - tm_mean_p), -2.5, 2.5))
        tm_stops_delta = float(np.clip(2.0 * (c.stops_completed - tm_mean_s), -2.0, 2.0))

        tr_row = traj.get(c.driver_number)
        if tr_row is not None:
            p3_rel, p5_rel, lead_cl, ah_cl, bh_cl = tr_row
        else:
            p3_rel = float(np.clip(med_pace - lat_pace, -3.0, 3.0))
            p5_rel = p3_rel
            lead_cl = 0.0
            ah_cl = 0.0
            bh_cl = 0.0

        dn = c.driver_number
        s_bal = float(
            np.clip((s3_d.get(dn, 0.0) - s1_d.get(dn, 0.0)) + s2_d.get(dn, 0.0) * 0.25, -2.0, 2.0)
        )

        x_mat[i] = np.array(
            [
                math.log(pw),
                math.log(pp / (1.0 - pp)),
                math.log(pt / (1.0 - pt)),
                ep / 20.0,
                es / 3.0,
                cur_pos / 20.0,
                grid_pos / 20.0,
                (grid_pos - cur_pos) / 20.0,
                math.log1p(min(max(gap_leader, 0.0), 120.0)),
                math.log1p(min(interval_ahead, 30.0)),
                float(np.clip(lat_pace - min_pace, -2.0, 6.0)),
                float(np.clip(lat_pace - med_pace, -4.0, 4.0)),
                float(np.clip(c.alpha_std, 0.05, 1.5)),
                float(c.stops_completed) / 3.0,
                float(c.stops_completed) - med_stops,
                float(c.tyre_age) / 40.0,
                float(c.tyre_age) / v_lap,
                oh_s,
                oh_m,
                oh_h,
                oh_w,
                float(np.clip(c.beta_mean, -0.3, 0.3)),
                float(np.clip(q_gap, -2.5, 4.0)),
                float(c.dnf_rate_per_lap * 100.0),
                progress,
                rem_frac,
                float(grid.wetness_state) / 2.0,
                sc_any,
                # Extended 14 v4 trajectory + relational context features
                float(v_pos[i]) / 20.0,
                math.log1p(min(v_gaps[i], 120.0)),
                p3_rel,
                p5_rel,
                lead_cl,
                ah_cl,
                bh_cl,
                tm_pace_delta,
                tm_stops_delta,
                float(np.clip((c.st_speed_kph - st_med) / 10.0, -2.5, 2.5)),
                eff_sc_next5,
                eff_sc_rem,
                s_bal,
                needs_stop_list[i],
            ],
            dtype=np.float32,
        )
        mk[i] = 1.0

    # Pairwise relational edge tensor [22, 22, 8]
    gaps = [float(by_drv_fc[c.driver_number].current_gap_to_leader_s) for c in cars]
    n_c = len(cars)
    for i in range(n_c):
        ci = cars[i]
        for j in range(n_c):
            cj = cars[j]
            dg = gaps[j] - gaps[i]  # >0 means i ahead of j on track
            dvg = v_gaps[j] - v_gaps[i]  # >0 means i virtually ahead of j
            dp_proj = (paces[j] - paces[i]) * float(rem_laps)
            e_mat[i, j] = np.array(
                [
                    float(np.clip(dg / 25.0, -2.0, 2.0)),
                    float(np.clip(dvg / 25.0, -2.0, 2.0)),
                    float(np.clip(dp_proj / 25.0, -3.0, 3.0)),
                    float(ci.stops_completed - cj.stops_completed) / 2.0,
                    float(cj.tyre_age - ci.tyre_age) / 25.0,
                    1.0 if abs(dg) < 1.5 and i != j else 0.0,
                    1.0 if abs(dg - pit_loss) < 4.0 and i != j else 0.0,
                    1.0 if (ci.team_name == cj.team_name and i != j) else 0.0,
                ],
                dtype=np.float32,
            )

    return drv_ids, x_mat, e_mat, s_mat, mk


def build_v4_prerace_snapshot(
    grid: SimInitialGrid,
    fc: LiveRaceFieldForecast | PreRaceSimulationBundle,
    *,
    practice: PracticeIntelligenceBundle,
    qualifying: QualifyingIntelligenceBundle | None,
    race_dir: Path | None,
    sc_timing: SCTimingModelBundle,
    neural_hawkes: NeuralHawkesBundle | None = None,
    circuit_prerace_priors: CircuitPreRacePriors | None = None,
) -> tuple[list[int], np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Build strictly causal Saturday-night padded [22, 26] node & [22, 22, 6] edge features."""
    fc_rows: list[Any] = list(
        cast(Any, getattr(fc, "drivers", getattr(fc, "driver_forecasts", ())))
    )
    by_drv_fc = {d.driver_number: d for d in fc_rows}
    cars = sorted(
        grid.cars,
        key=lambda c: c.cum_time_s,
    )[:MAX_CARS]

    drv_ids = [c.driver_number for c in cars]
    x_mat = np.zeros((MAX_CARS, PRE_NODE_DIM), dtype=np.float32)
    e_mat = np.zeros((MAX_CARS, MAX_CARS, PRE_EDGE_DIM), dtype=np.float32)
    s_mat = np.zeros((MAX_CARS, 5), dtype=np.float32)
    mk = np.zeros(MAX_CARS, dtype=np.float32)
    if not cars:
        return drv_ids, x_mat, e_mat, s_mat, mk

    qt = extract_quali_weekend_telemetry(race_dir)
    q_rank = cast(dict[int, int], qt.get("quali_rank", {}))
    q_gp = cast(dict[int, float], qt.get("quali_gap_pole", {}))
    q_gm = cast(dict[int, float], qt.get("quali_gap_med", {}))
    s1_d = cast(dict[int, float], qt.get("s1_delta", {}))
    s2_d = cast(dict[int, float], qt.get("s2_delta", {}))
    s3_d = cast(dict[int, float], qt.get("s3_delta", {}))
    st_d = cast(dict[int, float], qt.get("st_delta", {}))
    q_pr = cast(dict[int, float], qt.get("q_prog", {}))
    has_sec = float(qt.get("has_sectors", 0.0))
    fp1_d = cast(dict[int, float], qt.get("fp1_delta", {}))
    fp3_d = cast(dict[int, float], qt.get("fp3_delta", {}))

    fp2_lr_by_drv: dict[int, float] = {}
    fp2_deg_by_drv: dict[int, float] = {}
    team_fp2_lr: dict[str, list[float]] = {}
    all_fp2_lr: list[float] = []
    for lr in practice.long_runs:
        comp_adj = float(grid.compound_offset_vs_medium.get(lr.compound, 0.0))
        np_val = lr.fuel_adj_pace_s - comp_adj
        all_fp2_lr.append(np_val)
        team_fp2_lr.setdefault(lr.team_name, []).append(np_val)
        if lr.driver_number not in fp2_lr_by_drv:
            fp2_lr_by_drv[lr.driver_number] = np_val
            fp2_deg_by_drv[lr.driver_number] = lr.deg_slope_s_per_lap
    med_fp2_lr = float(np.median(all_fp2_lr)) if all_fp2_lr else 90.0
    comp_deg_base = float(grid.pooled_compound_slope_mean.get(cars[0].start_compound, 0.065))

    sc_fc = sc_timing.forecast(
        circuit=grid.circuit,
        current_lap=0,
        total_laps=grid.total_laps,
        rainfall=grid.rainfall,
        prev_sc_count=0,
        laps_since_last_sc=None,
        neural_hawkes=neural_hawkes,
    )
    sc_rem_p = float(sc_fc.prob_any_remaining)
    ret_elas = (
        float(circuit_prerace_priors.elasticity_multiplier(grid.circuit))
        if circuit_prerace_priors is not None
        else 1.0
    )

    team_q_gaps: dict[str, list[float]] = {}
    q_stand_gap: dict[int, float] = {}
    if qualifying is not None:
        for row in qualifying.cutoffs.standings:
            q_stand_gap[row.driver_number] = float(row.gap_to_pole_s)
    for c in cars:
        qg = q_gp.get(c.driver_number, q_stand_gap.get(c.driver_number, 1.0))
        team_q_gaps.setdefault(c.team_name, []).append(float(qg))

    fp2_deltas: list[float] = []
    qg_list: list[float] = []
    st_list: list[float] = []
    for i, c in enumerate(cars):
        dn = c.driver_number
        d_fc = by_drv_fc.get(dn)
        pw = float(np.clip(d_fc.prob_win, 1e-4, 1.0 - 1e-4)) if d_fc is not None else 0.05
        pp = float(np.clip(d_fc.prob_podium, 1e-4, 1.0 - 1e-4)) if d_fc is not None else 0.15
        pt = float(np.clip(d_fc.prob_points, 1e-4, 1.0 - 1e-4)) if d_fc is not None else 0.50
        ep = (
            float(np.clip(d_fc.expected_finish_pos, 1.0, 22.0))
            if d_fc is not None
            else float(i + 1)
        )
        es = (
            float(
                np.clip(
                    getattr(d_fc, "expected_stops_remaining", 1.5),
                    0.0,
                    3.0,
                )
            )
            if d_fc is not None
            else 1.5
        )
        s_mat[i] = [pw, pp, pt, ep, es]

        grid_pos = float(i + 1)
        qr = float(q_rank.get(dn, i + 1))
        pen_delta = float(np.clip((grid_pos - qr) / 10.0, -1.5, 2.0))
        qg_pole = float(np.clip(q_gp.get(dn, q_stand_gap.get(dn, 1.0)), 0.0, 6.0))
        qg_med = float(np.clip(q_gm.get(dn, qg_pole - 1.0), -2.5, 4.0))
        tm_q = team_q_gaps.get(c.team_name, [qg_pole])
        tm_q_delta = float(np.clip(2.0 * (qg_pole - float(np.mean(tm_q))), -2.5, 2.5))

        has_fp2 = 1.0 if dn in fp2_lr_by_drv else 0.0
        fp2_d = (
            float(np.clip(fp2_lr_by_drv[dn] - med_fp2_lr, -3.0, 3.0))
            if dn in fp2_lr_by_drv
            else 0.0
        )
        tm_fp2 = team_fp2_lr.get(c.team_name, [])
        tm_fp2_d = (
            float(np.clip(float(np.mean(tm_fp2)) - med_fp2_lr, -3.0, 3.0)) if tm_fp2 else fp2_d
        )
        deg_d = (
            float(np.clip((fp2_deg_by_drv[dn] - comp_deg_base) * 20.0, -2.0, 2.0))
            if dn in fp2_deg_by_drv
            else 0.0
        )
        fp13_vals = [m[dn] for m in (fp1_d, fp3_d) if dn in m]
        fp13_d = float(np.mean(fp13_vals)) if fp13_vals else 0.0
        st_val = float(st_d.get(dn, 0.0))

        fp2_deltas.append(fp2_d)
        qg_list.append(qg_pole)
        st_list.append(st_val)

        x_mat[i] = np.array(
            [
                math.log(pw),
                math.log(pp / (1.0 - pp)),
                math.log(pt / (1.0 - pt)),
                ep / 20.0,
                es / 3.0,
                grid_pos / 20.0,
                qr / 20.0,
                pen_delta,
                qg_pole,
                qg_med,
                tm_q_delta,
                float(q_pr.get(dn, 0.0)),
                st_val,
                has_sec,
                float(s1_d.get(dn, 0.0)),
                float(s2_d.get(dn, 0.0)),
                float(s3_d.get(dn, 0.0)),
                fp2_d,
                tm_fp2_d,
                deg_d,
                has_fp2,
                fp13_d,
                ret_elas,
                float(np.clip(grid.circuit_overtake_rate, 0.0, 1.0)),
                float(grid.pit_lane_loss_s) / 30.0,
                sc_rem_p,
            ],
            dtype=np.float32,
        )
        mk[i] = 1.0

    # Build pairwise pre-race edges [22, 22, 6]
    n_c = len(cars)
    for i in range(n_c):
        ci = cars[i]
        for j in range(n_c):
            cj = cars[j]
            g_diff = float((j - i) / 10.0)  # >0 if i starts ahead of j
            e_mat[i, j] = np.array(
                [
                    g_diff,
                    float(np.clip((qg_list[j] - qg_list[i]) / 2.0, -2.5, 2.5)),
                    float(np.clip((fp2_deltas[j] - fp2_deltas[i]) / 2.0, -2.5, 2.5)),
                    float(np.clip(st_list[i] - st_list[j], -2.5, 2.5)),
                    1.0 if (ci.team_name == cj.team_name and i != j) else 0.0,
                    1.0 if abs(i - j) <= 2 and i != j else 0.0,
                ],
                dtype=np.float32,
            )
    return drv_ids, x_mat, e_mat, s_mat, mk


# ---------------------------------------------------------------------------
# Pure-NumPy Inference Bundles (Zero PyTorch runtime dependency!)
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class FieldRankGBDTBundle:
    """Loaded CatBoost/XGBoost/LightGBM within-race field rankers for v4 3-way stacking."""

    m_win: tuple[Any, ...]
    m_pod: tuple[Any, ...]
    m_pts: tuple[Any, ...]
    m_stops: tuple[Any, ...]

    @classmethod
    def load(cls, path: Path | None) -> FieldRankGBDTBundle | None:
        if path is None or not path.is_file():
            return None
        with path.open("rb") as fh:
            raw = pickle.load(fh)  # noqa: S301
        if not isinstance(raw, dict):
            return None
        return cls(
            m_win=tuple(raw["m_win"]),
            m_pod=tuple(raw["m_pod"]),
            m_pts=tuple(raw["m_pts"]),
            m_stops=tuple(raw["m_stops"]),
        )

    def predict_active(
        self, x_active: np.ndarray
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """Predict normalized win/podium/points odds and remaining stops for active cars."""
        ctx_mean = np.mean(x_active, axis=0, keepdims=True)
        feat = np.hstack([x_active, x_active[:, :6] - ctx_mean[:, :6]])
        pw = np.mean(
            [np.asarray(m.predict_proba(feat), dtype=float)[:, 1] for m in self.m_win],
            axis=0,
        )
        pp = np.mean(
            [np.asarray(m.predict_proba(feat), dtype=float)[:, 1] for m in self.m_pod],
            axis=0,
        )
        pt = np.mean(
            [np.asarray(m.predict_proba(feat), dtype=float)[:, 1] for m in self.m_pts],
            axis=0,
        )
        es = np.mean(
            [np.asarray(m.predict(feat), dtype=float) for m in self.m_stops],
            axis=0,
        )
        pw = np.maximum(pw, 1e-6)
        pw = pw / max(float(np.sum(pw)), 1e-12)
        return (
            pw,
            np.clip(pp, 1e-4, 1.0 - 1e-4),
            np.clip(pt, 1e-4, 1.0 - 1e-4),
            np.clip(es, 0.0, 4.0),
        )


@dataclass(frozen=True)
class PairwiseSetTransformerBundle:
    """Zero-dependency pure-NumPy ensemble for EvoPairwiseSetTransformerV4 & PreRaceV4."""

    xm: np.ndarray
    xs: np.ndarray
    em: np.ndarray
    es: np.ndarray
    n_blocks: int
    n_heads: int
    models: tuple[dict[str, np.ndarray], ...]
    stacker_weights: dict[str, Any] | None = None
    stack3_weights: dict[str, Any] | None = None
    gbdt: FieldRankGBDTBundle | None = None

    @classmethod
    def load(
        cls,
        path: Path,
        meta_path: Path | None = None,
        meta_key: str = "midrace",
        gbdt_path: Path | None = None,
    ) -> PairwiseSetTransformerBundle | None:
        if not path.is_file():
            return None
        with np.load(path, allow_pickle=False) as raw:
            files = raw.files
            n_m = int(raw["n_models"])
            n_blocks = int(raw["n_blocks"])
            n_heads = int(raw["n_heads"])
            models: list[dict[str, np.ndarray]] = []
            for idx in range(n_m):
                pfx = f"m{idx}_"
                models.append(
                    {
                        k[len(pfx) :]: np.array(raw[k], dtype=np.float32)
                        for k in files
                        if k.startswith(pfx)
                    }
                )
            xm = np.array(raw["xm"], dtype=np.float32)
            xs = np.maximum(np.array(raw["xs"], dtype=np.float32), 1e-4)
            em = np.array(raw["em"], dtype=np.float32)
            es = np.maximum(np.array(raw["es"], dtype=np.float32), 1e-4)

        stacker: dict[str, Any] | None = None
        stack3: dict[str, Any] | None = None
        if meta_path is not None and meta_path.is_file():
            raw_m = json.loads(meta_path.read_text(encoding="utf-8"))
            if isinstance(raw_m, dict):
                if meta_key in raw_m:
                    stacker = raw_m[meta_key]
                s3_key = f"{meta_key}_stack3"
                if s3_key in raw_m:
                    stack3 = raw_m[s3_key]
        gbdt_b = FieldRankGBDTBundle.load(gbdt_path)
        return cls(
            xm=xm,
            xs=xs,
            em=em,
            es=es,
            n_blocks=n_blocks,
            n_heads=n_heads,
            models=tuple(models),
            stacker_weights=stacker,
            stack3_weights=stack3,
            gbdt=gbdt_b,
        )

    def _forward_one(
        self,
        p: dict[str, np.ndarray],
        xn: np.ndarray,
        en: np.ndarray,
        sim_in: np.ndarray,
        mask_in: np.ndarray,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        h = xn @ p["in_proj.0.weight"].T + p["in_proj.0.bias"]
        h = _layernorm_np(h, p["in_proj.1.weight"], p["in_proj.1.bias"])
        h = _silu_np(h)

        bsz, n_c, d_m = h.shape
        n_h = self.n_heads
        d_h = d_m // n_h
        kpm = (mask_in < 0.5)[:, None, None, :]  # (B, 1, 1, N)
        m_pair = mask_in[:, :, None] * mask_in[:, None, :]  # (B, N, N)
        row_denom = np.maximum(np.sum(mask_in, axis=1, keepdims=True)[:, :, None], 1.0)

        for b_i in range(self.n_blocks):
            bp = f"blocks.{b_i}."
            hn = _layernorm_np(h, p[f"{bp}ln1.weight"], p[f"{bp}ln1.bias"])
            qkv = hn @ p[f"{bp}qkv.weight"].T + p[f"{bp}qkv.bias"]
            q, k, v = qkv[..., :d_m], qkv[..., d_m : 2 * d_m], qkv[..., 2 * d_m :]
            qh = np.transpose(q.reshape(bsz, n_c, n_h, d_h), (0, 2, 1, 3))
            kh = np.transpose(k.reshape(bsz, n_c, n_h, d_h), (0, 2, 1, 3))
            vh = np.transpose(v.reshape(bsz, n_c, n_h, d_h), (0, 2, 1, 3))

            eh1 = _silu_np(en @ p[f"{bp}edge_bias.0.weight"].T + p[f"{bp}edge_bias.0.bias"])
            eb = eh1 @ p[f"{bp}edge_bias.2.weight"].T + p[f"{bp}edge_bias.2.bias"]  # (B, N, N, H)
            eb_h = np.transpose(eb, (0, 3, 1, 2))  # (B, H, N, N)

            scores = (qh @ np.swapaxes(kh, -1, -2)) / math.sqrt(float(d_h)) + eb_h
            scores = np.where(kpm, -1e9, scores)
            scores -= np.max(scores, axis=-1, keepdims=True)
            ex = np.exp(scores)
            attn_w = ex / np.maximum(np.sum(ex, axis=-1, keepdims=True), 1e-12)
            ctx_a = np.transpose(attn_w @ vh, (0, 2, 1, 3)).reshape(bsz, n_c, d_m)
            attn_out = ctx_a @ p[f"{bp}out_proj.weight"].T + p[f"{bp}out_proj.bias"]

            emsg = _silu_np(en @ p[f"{bp}edge_msg.0.weight"].T + p[f"{bp}edge_msg.0.bias"])
            emsg = emsg @ p[f"{bp}edge_msg.2.weight"].T + p[f"{bp}edge_msg.2.bias"]
            e_agg = np.sum(emsg * m_pair[..., None], axis=2) / row_denom
            h = h + attn_out + float(p[f"{bp}edge_gamma"].item()) * e_agg

            hn2 = _layernorm_np(h, p[f"{bp}ln2.weight"], p[f"{bp}ln2.bias"])
            ff1 = _gelu_np(hn2 @ p[f"{bp}ffn.0.weight"].T + p[f"{bp}ffn.0.bias"])
            ff2 = ff1 @ p[f"{bp}ffn.3.weight"].T + p[f"{bp}ffn.3.bias"]
            h = h + ff2

        m_exp = mask_in[:, :, None]
        denom = np.maximum(np.sum(m_exp, axis=1, keepdims=True), 1.0)
        pooled = np.sum(h * m_exp, axis=1, keepdims=True) / denom
        h_cat = np.concatenate([h, np.broadcast_to(pooled, h.shape)], axis=-1)
        dh = _layernorm_np(h_cat, p["head.0.weight"], p["head.0.bias"])
        dh = _silu_np(dh @ p["head.1.weight"].T + p["head.1.bias"])
        delta = dh @ p["head.4.weight"].T + p["head.4.bias"]

        gate = _sigmoid_np(p["alpha"]).reshape(1, 1, 5)
        sim_pw = np.clip(sim_in[:, :, 0], 1e-4, 1.0 - 1e-4)
        sim_pp = np.clip(sim_in[:, :, 1], 1e-4, 1.0 - 1e-4)
        sim_pt = np.clip(sim_in[:, :, 2], 1e-4, 1.0 - 1e-4)
        sim_ep = sim_in[:, :, 3]
        sim_es = sim_in[:, :, 4]

        w_logits = np.log(sim_pw) + gate[:, :, 0] * delta[:, :, 0]
        w_logits = np.where(mask_in > 0.5, w_logits, -1e9)
        w_logits -= np.max(w_logits, axis=-1, keepdims=True)
        ex_w = np.exp(w_logits)
        p_win = ex_w / np.maximum(np.sum(ex_w, axis=-1, keepdims=True), 1e-12)

        p_pod = _sigmoid_np(np.log(sim_pp / (1.0 - sim_pp)) + gate[:, :, 1] * delta[:, :, 1])
        p_pts = _sigmoid_np(np.log(sim_pt / (1.0 - sim_pt)) + gate[:, :, 2] * delta[:, :, 2])
        exp_pos = np.clip(sim_ep + gate[:, :, 3] * delta[:, :, 3] * 2.0, 1.0, 22.0)
        exp_stops = np.clip(sim_es + gate[:, :, 4] * delta[:, :, 4] * 1.0, 0.0, 3.0)
        return p_win, p_pod, p_pts, exp_pos, exp_stops

    def predict_snapshot(
        self,
        x_in: np.ndarray,
        e_in: np.ndarray,
        sim_in: np.ndarray,
        mask_in: np.ndarray,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        xn = ((x_in - self.xm) / self.xs).astype(np.float32)
        en = ((e_in - self.em) / self.es).astype(np.float32)
        pw_acc = np.zeros_like(sim_in[:, :, 0], dtype=np.float32)
        pp_acc = np.zeros_like(pw_acc)
        pt_acc = np.zeros_like(pw_acc)
        ep_acc = np.zeros_like(pw_acc)
        es_acc = np.zeros_like(pw_acc)
        n_m = float(len(self.models))
        for m in self.models:
            pw, pp, pt, ep, es = self._forward_one(m, xn, en, sim_in, mask_in)
            pw_acc += pw / n_m
            pp_acc += pp / n_m
            pt_acc += pt / n_m
            ep_acc += ep / n_m
            es_acc += es / n_m
        return pw_acc, pp_acc, pt_acc, ep_acc, es_acc

    def blend_with_sim(
        self,
        *,
        drv_ids: list[int],
        pw_model: np.ndarray,
        pp_model: np.ndarray,
        pt_model: np.ndarray,
        ep_model: np.ndarray,
        es_model: np.ndarray,
        fc: LiveRaceFieldForecast | PreRaceSimulationBundle,
        progress: float = 0.5,
        default_w_nn: float = 0.50,
        x_active: np.ndarray | None = None,
        sim_overrides: dict[int, tuple[float, float, float, float, float]] | None = None,
    ) -> dict[int, tuple[float, float, float, float, float]]:
        """Blend Sim20 predictions with PairwiseSetTransformer (+ FieldRankGBDT 3-way stack)."""
        fc_rows: list[Any] = list(
            cast(Any, getattr(fc, "drivers", getattr(fc, "driver_forecasts", ())))
        )
        by_dn = {d.driver_number: d for d in fc_rows}
        sw = self.stacker_weights or {}
        s3 = self.stack3_weights

        if s3 is not None and self.gbdt is not None and x_active is not None:
            g_pw, g_pp, g_pt, g_es = self.gbdt.predict_active(x_active)
            ww = [float(v) for v in s3.get("weights_win", [0.1, 0.5, 0.4])]
            wp = [float(v) for v in s3.get("weights_pod", [0.1, 0.4, 0.5])]
            wt = [float(v) for v in s3.get("weights_pts", [0.1, 0.4, 0.5])]
            ws = [float(v) for v in s3.get("weights_stops", [0.1, 0.4, 0.5])]
            out_3: dict[int, tuple[float, float, float, float, float]] = {}
            for idx, dn in enumerate(drv_ids):
                if sim_overrides is not None and dn in sim_overrides:
                    s_pw, s_pp, s_pt, s_ep, s_es = sim_overrides[dn]
                else:
                    d_fc = by_dn[dn]
                    s_pw = float(d_fc.prob_win)
                    s_pp = float(d_fc.prob_podium)
                    s_pt = float(d_fc.prob_points)
                    s_ep = float(d_fc.expected_finish_pos)
                    s_es = float(getattr(d_fc, "expected_stops_remaining", 1.5))
                pw = ww[0] * s_pw + ww[1] * float(pw_model[idx]) + ww[2] * float(g_pw[idx])
                pp = wp[0] * s_pp + wp[1] * float(pp_model[idx]) + wp[2] * float(g_pp[idx])
                pt = wt[0] * s_pt + wt[1] * float(pt_model[idx]) + wt[2] * float(g_pt[idx])
                ep = (1.0 - ww[1]) * s_ep + ww[1] * float(ep_model[idx])
                es = ws[0] * s_es + ws[1] * float(es_model[idx]) + ws[2] * float(g_es[idx])
                out_3[dn] = (pw, pp, pt, ep, es)
            return out_3

        if "w_nn_early" in sw and "w_nn_late" in sw:
            w_nn = float(
                np.clip(
                    (1.0 - progress) * float(sw["w_nn_early"]) + progress * float(sw["w_nn_late"]),
                    0.0,
                    1.0,
                )
            )
        elif "w_nn" in sw:
            w_nn = float(np.clip(float(sw["w_nn"]), 0.0, 1.0))
        else:
            w_nn = float(np.clip(default_w_nn, 0.0, 1.0))

        w_pod = float(np.clip(float(sw.get("w_pod_nn", w_nn)), 0.0, 1.0))
        w_pts = float(np.clip(float(sw.get("w_pts_nn", w_nn)), 0.0, 1.0))
        w_stops = float(np.clip(float(sw.get("w_stops_nn", w_nn)), 0.0, 1.0))

        out: dict[int, tuple[float, float, float, float, float]] = {}
        for idx, dn in enumerate(drv_ids):
            if sim_overrides is not None and dn in sim_overrides:
                s_pw, s_pp, s_pt, s_ep, s_es = sim_overrides[dn]
            else:
                d_fc = by_dn[dn]
                s_pw = float(d_fc.prob_win)
                s_pp = float(d_fc.prob_podium)
                s_pt = float(d_fc.prob_points)
                s_ep = float(d_fc.expected_finish_pos)
                s_es = float(getattr(d_fc, "expected_stops_remaining", 1.5))
            pw = (1.0 - w_nn) * s_pw + w_nn * float(pw_model[idx])
            pp = (1.0 - w_pod) * s_pp + w_pod * float(pp_model[idx])
            pt = (1.0 - w_pts) * s_pt + w_pts * float(pt_model[idx])
            ep = (1.0 - w_nn) * s_ep + w_nn * float(ep_model[idx])
            es = (1.0 - w_stops) * s_es + w_stops * float(es_model[idx])
            out[dn] = (pw, pp, pt, ep, es)
        return out

    def refine_forecast(
        self,
        grid: SimInitialGrid,
        fc: LiveRaceFieldForecast,
        *,
        blend: float = 0.50,
        grid_pos_by_drv: dict[int, int] | None = None,
        quali_gaps: dict[int, float] | None = None,
        quali_telem: dict[str, Any] | None = None,
        race_laps: list[LapRecord] | None = None,
    ) -> LiveRaceFieldForecast:
        """Refine LiveRaceFieldForecast while conserving sum(win)=1, sum(pod)=3, sum(pts)=10."""
        drv_ids, x_mat, e_mat, s_mat, mk = build_v4_midrace_snapshot(
            grid,
            fc,
            grid_pos_by_drv=grid_pos_by_drv,
            quali_gaps=quali_gaps,
            quali_telem=quali_telem,
            race_laps=race_laps,
        )
        if not drv_ids:
            return fc
        pw_m, pp_m, pt_m, ep_m, es_m = self.predict_snapshot(
            x_mat[None, ...], e_mat[None, ...], s_mat[None, ...], mk[None, ...]
        )
        progress = float(grid.decision_lap / max(grid.total_laps, 1))
        blended = self.blend_with_sim(
            drv_ids=drv_ids,
            pw_model=pw_m[0],
            pp_model=pp_m[0],
            pt_model=pt_m[0],
            ep_model=ep_m[0],
            es_model=es_m[0],
            fc=fc,
            progress=progress,
            default_w_nn=blend,
            x_active=x_mat[mk > 0.5],
        )
        raw_w = [
            max(0.0, blended[d.driver_number][0] if d.driver_number in blended else d.prob_win)
            for d in fc.drivers
        ]
        raw_p = [
            blended[d.driver_number][1] if d.driver_number in blended else d.prob_podium
            for d in fc.drivers
        ]
        raw_t = [
            blended[d.driver_number][2] if d.driver_number in blended else d.prob_points
            for d in fc.drivers
        ]
        raw_e = [
            blended[d.driver_number][3] if d.driver_number in blended else d.expected_finish_pos
            for d in fc.drivers
        ]
        raw_s = [
            blended[d.driver_number][4]
            if d.driver_number in blended
            else d.expected_stops_remaining
            for d in fc.drivers
        ]

        w_sum = max(sum(raw_w), 1e-12)
        p_proj = _project_logit_sum(raw_p, 3.0)
        t_proj = _project_logit_sum(raw_t, 10.0)
        final_drvs = [
            d.model_copy(
                update={
                    "prob_win": float(rw / w_sum),
                    "prob_podium": pp,
                    "prob_points": pt,
                    "expected_finish_pos": round(ep, 3),
                    "expected_stops_remaining": round(max(0.0, es), 3),
                }
            )
            for d, rw, pp, pt, ep, es in zip(
                fc.drivers, raw_w, p_proj, t_proj, raw_e, raw_s, strict=True
            )
        ]
        top_drv = max(final_drvs, key=lambda d: d.prob_win)
        return fc.model_copy(
            update={
                "drivers": final_drvs,
                "projected_winner_code": top_drv.driver_code,
                "projected_winner_prob": top_drv.prob_win,
            }
        )

    def refine_prerace_bundle(
        self,
        pre_bundle: PreRaceSimulationBundle,
        *,
        practice: PracticeIntelligenceBundle,
        qualifying: QualifyingIntelligenceBundle | None,
        sc_timing: SCTimingModelBundle,
        race_dir: Path | None = None,
        neural_hawkes: NeuralHawkesBundle | None = None,
        circuit_prerace_priors: CircuitPreRacePriors | None = None,
    ) -> PreRaceSimulationBundle:
        """Refine PreRaceSimulationBundle using Lap-0 EvoSetTransformer + FieldRankGBDT stack."""
        if not pre_bundle.driver_forecasts:
            return pre_bundle
        drv_ids, x_mat, e_mat, s_mat, mk = build_v4_prerace_snapshot(
            pre_bundle.prerace_grid,
            pre_bundle,
            practice=practice,
            qualifying=qualifying,
            race_dir=race_dir,
            sc_timing=sc_timing,
            neural_hawkes=neural_hawkes,
            circuit_prerace_priors=circuit_prerace_priors,
        )
        if not drv_ids:
            return pre_bundle
        pw_m, pp_m, pt_m, ep_m, es_m = self.predict_snapshot(
            x_mat[None, ...], e_mat[None, ...], s_mat[None, ...], mk[None, ...]
        )
        blended = self.blend_with_sim(
            drv_ids=drv_ids,
            pw_model=pw_m[0],
            pp_model=pp_m[0],
            pt_model=pt_m[0],
            ep_model=ep_m[0],
            es_model=es_m[0],
            fc=pre_bundle,
            progress=0.0,
            default_w_nn=0.75,
            x_active=x_mat[mk > 0.5],
        )
        raw_w = [
            max(0.0, blended[d.driver_number][0] if d.driver_number in blended else d.prob_win)
            for d in pre_bundle.driver_forecasts
        ]
        raw_p = [
            blended[d.driver_number][1] if d.driver_number in blended else d.prob_podium
            for d in pre_bundle.driver_forecasts
        ]
        raw_t = [
            blended[d.driver_number][2] if d.driver_number in blended else d.prob_points
            for d in pre_bundle.driver_forecasts
        ]
        raw_e = [
            blended[d.driver_number][3] if d.driver_number in blended else d.expected_finish_pos
            for d in pre_bundle.driver_forecasts
        ]
        w_sum = max(sum(raw_w), 1e-12)
        p_proj = _project_logit_sum(raw_p, 3.0)
        t_proj = _project_logit_sum(raw_t, 10.0)
        final_drvs = [
            d.model_copy(
                update={
                    "prob_win": round(float(rw / w_sum), 4),
                    "prob_podium": round(float(pp), 4),
                    "prob_points": round(float(pt), 4),
                    "expected_finish_pos": round(float(ep), 2),
                    "grid_delta": round(float(d.grid_position) - float(ep), 2),
                }
            )
            for d, rw, pp, pt, ep in zip(
                pre_bundle.driver_forecasts, raw_w, p_proj, t_proj, raw_e, strict=True
            )
        ]
        final_drvs.sort(key=lambda d: d.expected_finish_pos)
        return pre_bundle.model_copy(update={"driver_forecasts": final_drvs})


# ---------------------------------------------------------------------------
# Parallel 5-Fold OOF + Holdout Dataset Export (Mid-Race + Lap-0 Pre-Race)
# ---------------------------------------------------------------------------


_EXP_WORKER: dict[str, Any] = {}


def _init_v4_worker(
    data_dir: Path,
    priors_by_key: dict[int, PriorParams],
    models_json_by_key: dict[int, str],
    sc_bundle_by_key: dict[int, Any],
    dnf_bundle_by_key: dict[int, Any],
    ov_bundle_by_key: dict[int, Any],
    ml7_path: Path | None,
    circuit_prerace_priors: CircuitPreRacePriors,
    neural_hawkes: NeuralHawkesBundle | None,
) -> None:
    from f1_core.models.ml7_pace import ML7PaceBundle

    ml7_b = ML7PaceBundle.load(ml7_path) if (ml7_path is not None and ml7_path.exists()) else None
    _EXP_WORKER.clear()
    _EXP_WORKER.update(
        {
            "data_dir": data_dir,
            "priors_by_key": priors_by_key,
            "models_json_by_key": models_json_by_key,
            "sc_bundle_by_key": sc_bundle_by_key,
            "dnf_bundle_by_key": dnf_bundle_by_key,
            "ov_bundle_by_key": ov_bundle_by_key,
            "ml7_bundle": ml7_b,
            "circuit_prerace_priors": circuit_prerace_priors,
            "neural_hawkes": neural_hawkes,
        }
    )


def _export_v4_one_race(args: tuple[Any, int, int, int]) -> dict[str, Any]:
    from f1_core.eval.race_outcome_bench import (
        _build_zero_leakage_circuit_priors,
        extract_actual_finish_order,
        extract_actual_remaining_stops,
        load_practice_and_quali_for_race,
    )
    from f1_core.ingest.loader import load_race
    from f1_core.ingest.manifest import resolve_race_dir
    from f1_core.sim.grid import _load_causal_quali_gaps, build_sim_grid_at_lap
    from f1_core.sim.prerace import build_prerace_grid
    from f1_core.sim.rust_accel import forecast_live_field_rust

    spec, split_id, fold_id, model_key = args
    data_dir = cast(Path, _EXP_WORKER["data_dir"])
    priors = cast("PriorParams", _EXP_WORKER["priors_by_key"][model_key])
    models_json = cast(str, _EXP_WORKER["models_json_by_key"][model_key])
    sc_bundle = _EXP_WORKER["sc_bundle_by_key"][model_key]
    dnf_bundle = _EXP_WORKER["dnf_bundle_by_key"][model_key]
    ov_bundle = _EXP_WORKER["ov_bundle_by_key"][model_key]
    ml7_bundle = cast("ML7PaceBundle | None", _EXP_WORKER["ml7_bundle"])
    circ_pre_priors = cast("CircuitPreRacePriors", _EXP_WORKER["circuit_prerace_priors"])
    nh_bundle = cast("NeuralHawkesBundle | None", _EXP_WORKER["neural_hawkes"])

    race = load_race(spec, data_dir)
    rdir = resolve_race_dir(spec, data_dir)
    final_rank = extract_actual_finish_order(race, data_dir)
    quali_gaps = _load_causal_quali_gaps(rdir)
    quali_telem = extract_quali_weekend_telemetry(rdir)
    lap1_pos = {lp.driver_number: lp.race_position_finish for lp in race.laps if lp.lap_number == 1}
    c_ov_rate = float(ov_bundle.circuit_pass_rates.get(race.circuit, ov_bundle.global_pass_rate))
    c_sc_rate = float(sc_bundle.circuit_sc_rates.get(race.circuit, sc_bundle.global_lap_rate))

    # 1. Mid-Race 10-checkpoint export
    mid_x: list[np.ndarray] = []
    mid_e: list[np.ndarray] = []
    mid_sim: list[np.ndarray] = []
    mid_yw: list[np.ndarray] = []
    mid_yp: list[np.ndarray] = []
    mid_yt: list[np.ndarray] = []
    mid_ypos: list[np.ndarray] = []
    mid_ystops: list[np.ndarray] = []
    mid_mk: list[np.ndarray] = []
    mid_ck: list[float] = []

    for frac in MID_CHECKPOINTS:
        dlap = max(3, min(race.total_laps - 3, round(race.total_laps * frac)))
        try:
            grid = build_sim_grid_at_lap(
                race,
                priors,
                dlap,
                data_dir=data_dir,
                circuit_overtake_rate=c_ov_rate,
                circuit_sc_rate=c_sc_rate,
                dnf_hazard=dnf_bundle,
                ml7_pace=ml7_bundle,
                ml7_pace_blend=0.0,
                sc_timing=sc_bundle,
                neural_hawkes=nh_bundle,
            )
            fc = forecast_live_field_rust(
                grid,
                models_json_override=models_json,
                n_rollouts=240,
                seed=42 + race.spec.session_key + dlap,
            )
        except ValueError:
            continue

        drv_ids, x_mat, e_mat, s_mat, mk = build_v4_midrace_snapshot(
            grid,
            fc,
            grid_pos_by_drv=lap1_pos,
            quali_gaps=quali_gaps,
            quali_telem=quali_telem,
            race_laps=race.laps,
        )
        if len(drv_ids) < 6:
            continue

        rem_s_map = extract_actual_remaining_stops(race, dlap)
        yw = np.zeros(MAX_CARS, dtype=np.float32)
        yp = np.zeros(MAX_CARS, dtype=np.float32)
        yt = np.zeros(MAX_CARS, dtype=np.float32)
        ypos = np.zeros(MAX_CARS, dtype=np.float32)
        ystops = np.zeros(MAX_CARS, dtype=np.float32)
        for i, dn in enumerate(drv_ids):
            rk = final_rank.get(dn, 20)
            yw[i] = 1.0 if rk == 1 else 0.0
            yp[i] = 1.0 if rk <= 3 else 0.0
            yt[i] = 1.0 if rk <= 10 else 0.0
            ypos[i] = float(rk)
            ystops[i] = float(min(max(rem_s_map.get(dn, 0), 0), 4))

        if float(np.sum(yw)) > 0.5 and int(np.sum(mk)) >= 6:
            mid_x.append(x_mat)
            mid_e.append(e_mat)
            mid_sim.append(s_mat)
            mid_yw.append(yw)
            mid_yp.append(yp)
            mid_yt.append(yt)
            mid_ypos.append(ypos)
            mid_ystops.append(ystops)
            mid_mk.append(mk)
            mid_ck.append(frac)

    # 2. Lap-0 Pre-Race export
    pre_payload: dict[str, Any] | None = None
    try:
        practice, quali, _ = load_practice_and_quali_for_race(race, data_dir)
        circ_grid, rainfall = _build_zero_leakage_circuit_priors(
            race, priors, data_dir, ov_bundle, sc_bundle
        )
        pre_grid, _, _ = build_prerace_grid(
            practice=practice,
            qualifying=quali,
            circuit_priors=circ_grid,
            sc_timing=sc_bundle,
            start_compound="MEDIUM",
            rainfall=rainfall,
            circuit_prerace_priors=circ_pre_priors,
            use_circuit_retention=True,
            form_snapshot=None,
            form_weight=0.0,
        )
        pre_fc = forecast_live_field_rust(
            pre_grid,
            models_json_override=models_json,
            n_rollouts=240,
            seed=42 + race.spec.session_key,
        )
        drv_p, px_mat, pe_mat, ps_mat, p_mk = build_v4_prerace_snapshot(
            pre_grid,
            pre_fc,
            practice=practice,
            qualifying=quali,
            race_dir=rdir,
            sc_timing=sc_bundle,
            neural_hawkes=nh_bundle,
            circuit_prerace_priors=circ_pre_priors,
        )
        rem0_map = extract_actual_remaining_stops(race, 0)
        pyw = np.zeros(MAX_CARS, dtype=np.float32)
        pyp = np.zeros(MAX_CARS, dtype=np.float32)
        pyt = np.zeros(MAX_CARS, dtype=np.float32)
        pypos = np.zeros(MAX_CARS, dtype=np.float32)
        pystops = np.zeros(MAX_CARS, dtype=np.float32)
        for i, dn in enumerate(drv_p):
            rk = final_rank.get(dn, 20)
            pyw[i] = 1.0 if rk == 1 else 0.0
            pyp[i] = 1.0 if rk <= 3 else 0.0
            pyt[i] = 1.0 if rk <= 10 else 0.0
            pypos[i] = float(rk)
            pystops[i] = float(min(max(rem0_map.get(dn, 1), 0), 4))
        if float(np.sum(pyw)) > 0.5 and int(np.sum(p_mk)) >= 6:
            pre_payload = {
                "x": px_mat,
                "e": pe_mat,
                "sim": ps_mat,
                "yw": pyw,
                "yp": pyp,
                "yt": pyt,
                "ypos": pypos,
                "ystops": pystops,
                "mk": p_mk,
            }
    except (FileNotFoundError, ValueError):
        pre_payload = None

    return {
        "split": split_id,
        "fold": fold_id,
        "year": race.spec.year,
        "mid_x": mid_x,
        "mid_e": mid_e,
        "mid_sim": mid_sim,
        "mid_yw": mid_yw,
        "mid_yp": mid_yp,
        "mid_yt": mid_yt,
        "mid_ypos": mid_ypos,
        "mid_ystops": mid_ystops,
        "mid_mk": mid_mk,
        "mid_ck": mid_ck,
        "pre": pre_payload,
    }


def export_v4_datasets(
    *,
    data_dir: Path = DEFAULT_DATA_DIR,
    mid_npz: Path = DEFAULT_MID_NPZ,
    pre_npz: Path = DEFAULT_PRE_NPZ,
    ml7_path: Path = DEFAULT_ML7_PATH,
) -> tuple[Path, Path]:
    """Export 5-fold <=2024 OOF + sealed 2025/2026 Mid-Race and Pre-Race v4 datasets."""
    from f1_core.ingest.loader import load_race
    from f1_core.ingest.manifest import discover_cached_races, discover_expanded_train_specs
    from f1_core.models.dnf_hazard import fit_dnf_hazard_bundle
    from f1_core.models.overtake import OvertakeModelBundle
    from f1_core.models.pace_bayes import fit_priors
    from f1_core.models.pit_policy import PitPolicyBundle
    from f1_core.models.prerace_priors import fit_circuit_prerace_priors
    from f1_core.models.sc_timing import NeuralHawkesBundle, fit_sc_timing_bundle
    from f1_core.models.serialize import serialize_sim_models_json
    from f1_core.sim.grid import SimModelBundle

    exp_specs = discover_expanded_train_specs(data_dir, min_year=2018, max_year=2024)
    all_specs = discover_cached_races(data_dir, require_pits=True)
    tr_races = [load_race(s, data_dir) for s in exp_specs]
    h25_specs = [s for s in all_specs if s.split == "holdout_2025"]
    h26_specs = [s for s in all_specs if s.split == "reg_shift_2026"]

    gkf = GroupKFold(n_splits=5)
    labels = np.array([f"{r.spec.year}_{r.spec.circuit}" for r in tr_races])
    fold_by_sk: dict[int, int] = {}
    folds: dict[int, list[RaceData]] = {f: [] for f in range(5)}
    for f_id, (_, va_i) in enumerate(
        gkf.split(np.zeros(len(tr_races)), np.zeros(len(tr_races)), labels)
    ):
        for i in va_i:
            fold_by_sk[tr_races[i].spec.session_key] = f_id
        folds[f_id] = [tr_races[i] for i in range(len(tr_races)) if i not in set(va_i.tolist())]

    print(
        f"Fitting 5-fold OOF v4 models (XGB pit_xgb_weight=0.65) across {len(tr_races)} races...",
        flush=True,
    )
    nh_bundle = NeuralHawkesBundle.load()
    circ_pre_priors = fit_circuit_prerace_priors(DEFAULT_HIST_DIR, max_year=2024)

    def _build_bundle_for(races_sub: list[RaceData]) -> tuple[PriorParams, str, Any, Any, Any]:
        pr = fit_priors(races_sub)
        w_pit = _make_recency_weights(races_sub, 0.55)
        pit = PitPolicyBundle.fit_from_races(
            races_sub, pr, race_weights=w_pit, data_dir=data_dir, pit_xgb_weight=0.65
        )
        ge_races = [r for r in races_sub if r.spec.year >= 2022]
        ov = OvertakeModelBundle.fit_from_races(
            ge_races if len(ge_races) >= 8 else races_sub,
            pr,
            pass_cb_weight=0.5,
        )
        sc = fit_sc_timing_bundle(races_sub)
        dnf = fit_dnf_hazard_bundle(ge_races if len(ge_races) >= 8 else races_sub)
        bundle = SimModelBundle(
            pit_policy=pit, overtake=ov, sc_timing=sc, dnf_hazard=dnf, neural_hawkes=nh_bundle
        )
        return pr, serialize_sim_models_json(bundle), sc, dnf, ov

    priors_by_key: dict[int, PriorParams] = {}
    models_json_by_key: dict[int, str] = {}
    sc_bundle_by_key: dict[int, Any] = {}
    dnf_bundle_by_key: dict[int, Any] = {}
    ov_bundle_by_key: dict[int, Any] = {}
    for f_id in range(5):
        pr, mj, sc, dnf, ov = _build_bundle_for(folds[f_id])
        priors_by_key[f_id] = pr
        models_json_by_key[f_id] = mj
        sc_bundle_by_key[f_id] = sc
        dnf_bundle_by_key[f_id] = dnf
        ov_bundle_by_key[f_id] = ov

    pr_f, mj_f, sc_f, dnf_f, ov_f = _build_bundle_for(tr_races)
    priors_by_key[-1] = pr_f
    models_json_by_key[-1] = mj_f
    sc_bundle_by_key[-1] = sc_f
    dnf_bundle_by_key[-1] = dnf_f
    ov_bundle_by_key[-1] = ov_f

    tasks: list[tuple[Any, int, int, int]] = []
    for sp in exp_specs:
        tasks.append((sp, 0, fold_by_sk[sp.session_key], fold_by_sk[sp.session_key]))
    for sp in h25_specs:
        tasks.append((sp, 1, -1, -1))
    for sp in h26_specs:
        tasks.append((sp, 2, -1, -1))

    n_workers = min(8, os.cpu_count() or 4)
    print(
        f"Exporting {len(tasks)} races (10 mid checkpoints + Lap-0) across {n_workers} workers...",
        flush=True,
    )
    results: list[dict[str, Any]] = []
    with ProcessPoolExecutor(
        max_workers=n_workers,
        initializer=_init_v4_worker,
        initargs=(
            data_dir,
            priors_by_key,
            models_json_by_key,
            sc_bundle_by_key,
            dnf_bundle_by_key,
            ov_bundle_by_key,
            ml7_path if ml7_path.exists() else None,
            circ_pre_priors,
            nh_bundle,
        ),
    ) as pool:
        for res in pool.map(_export_v4_one_race, tasks, chunksize=4):
            results.append(res)

    mx, me, msim, myw, myp, myt, mypos, myst, mmk, msp, mfd, myr, mck = (
        [],
        [],
        [],
        [],
        [],
        [],
        [],
        [],
        [],
        [],
        [],
        [],
        [],
    )
    px, pe, psim, pyw, pyp, pyt, pypos, pyst, pmk, psp, pfd, pyr = (
        [],
        [],
        [],
        [],
        [],
        [],
        [],
        [],
        [],
        [],
        [],
        [],
    )
    for r in results:
        for i in range(len(r["mid_x"])):
            mx.append(r["mid_x"][i])
            me.append(r["mid_e"][i])
            msim.append(r["mid_sim"][i])
            myw.append(r["mid_yw"][i])
            myp.append(r["mid_yp"][i])
            myt.append(r["mid_yt"][i])
            mypos.append(r["mid_ypos"][i])
            myst.append(r["mid_ystops"][i])
            mmk.append(r["mid_mk"][i])
            msp.append(int(r["split"]))
            mfd.append(int(r["fold"]))
            myr.append(int(r["year"]))
            mck.append(float(r["mid_ck"][i]))
        pr_p = r["pre"]
        if pr_p is not None:
            px.append(pr_p["x"])
            pe.append(pr_p["e"])
            psim.append(pr_p["sim"])
            pyw.append(pr_p["yw"])
            pyp.append(pr_p["yp"])
            pyt.append(pr_p["yt"])
            pypos.append(pr_p["ypos"])
            pyst.append(pr_p["ystops"])
            pmk.append(pr_p["mk"])
            psp.append(int(r["split"]))
            pfd.append(int(r["fold"]))
            pyr.append(int(r["year"]))

    mid_npz.parent.mkdir(parents=True, exist_ok=True)
    savez_fn = cast("Any", np.savez_compressed)
    savez_fn(
        mid_npz,
        x=np.stack(mx),
        e=np.stack(me),
        sim=np.stack(msim),
        yw=np.stack(myw),
        yp=np.stack(myp),
        yt=np.stack(myt),
        ypos=np.stack(mypos),
        ystops=np.stack(myst),
        mk=np.stack(mmk),
        split=np.asarray(msp, dtype=np.int32),
        fold=np.asarray(mfd, dtype=np.int32),
        year=np.asarray(myr, dtype=np.int32),
        ckpt=np.asarray(mck, dtype=np.float32),
    )
    savez_fn(
        pre_npz,
        x=np.stack(px),
        e=np.stack(pe),
        sim=np.stack(psim),
        yw=np.stack(pyw),
        yp=np.stack(pyp),
        yt=np.stack(pyt),
        ypos=np.stack(pypos),
        ystops=np.stack(pyst),
        mk=np.stack(pmk),
        split=np.asarray(psp, dtype=np.int32),
        fold=np.asarray(pfd, dtype=np.int32),
        year=np.asarray(pyr, dtype=np.int32),
    )
    print(
        f"Exported Mid-Race ({len(mx)} snaps: tr={sum(s == 0 for s in msp)}, "
        f"h25={sum(s == 1 for s in msp)}, h26={sum(s == 2 for s in msp)}) -> {mid_npz}\n"
        f"Exported Pre-Race ({len(px)} races: tr={sum(s == 0 for s in psp)}, "
        f"h25={sum(s == 1 for s in psp)}, h26={sum(s == 2 for s in psp)}) -> {pre_npz}",
        flush=True,
    )
    return mid_npz, pre_npz


# ---------------------------------------------------------------------------
# Snapshot Evaluation & PyTorch GPU Training (RX 6800 XT ROCm)
# ---------------------------------------------------------------------------


def _eval_snap_metrics(
    pw: np.ndarray,
    pp: np.ndarray,
    pt: np.ndarray,
    ep: np.ndarray,
    es: np.ndarray,
    yw: np.ndarray,
    yp: np.ndarray,
    yt: np.ndarray,
    ypos: np.ndarray,
    ystops: np.ndarray,
    mk: np.ndarray,
) -> dict[str, float]:
    losses: list[float] = []
    hits: list[float] = []
    rhos: list[float] = []
    for i in range(pw.shape[0]):
        m = mk[i] > 0.5
        if not np.any(m) or float(np.sum(yw[i, m])) < 0.5:
            continue
        pi = np.maximum(pw[i, m], 1e-6)
        pi = pi / max(float(np.sum(pi)), 1e-9)
        w_idx = int(np.argmax(yw[i, m]))
        losses.append(float(-np.log(np.clip(pi[w_idx], 1e-6, 1.0))))
        pred_idx = int(np.argmax(np.where(m, pw[i], -1.0)))
        hits.append(1.0 if yw[i, pred_idx] > 0.5 else 0.0)
        if int(np.sum(m)) >= 6:
            res = spearmanr(ep[i, m], ypos[i, m])
            stat = float(res.statistic)  # type: ignore[union-attr]
            if math.isfinite(stat):
                rhos.append(stat)
    m_all = mk > 0.5
    return {
        "win_ll": round(float(np.mean(losses)) if losses else 3.0, 5),
        "win_top1": round(float(np.mean(hits)) if hits else 0.0, 4),
        "pod_brier": round(float(np.mean((pp[m_all] - yp[m_all]) ** 2)), 5),
        "pts_brier": round(float(np.mean((pt[m_all] - yt[m_all]) ** 2)), 5),
        "stops_mae": round(float(np.mean(np.abs(es[m_all] - ystops[m_all]))), 4),
        "rank_spearman": round(float(np.mean(rhos)) if rhos else 0.0, 4),
    }


def _train_pairwise_suite_on_npz(
    npz_path: Path,
    weights_out: Path,
    *,
    is_prerace: bool,
    d_model: int,
    n_blocks: int,
    n_heads: int,
    weight_decay: float,
    dropout: float,
    recency_lam: float,
    seeds: tuple[int, ...],
) -> dict[str, Any]:
    """Train EvoPairwiseSetTransformerV4 + DeepSets ablation strictly via 5-fold OOF on <=2024."""
    torch = importlib.import_module("torch")
    nn = importlib.import_module("torch.nn")
    f_mod = importlib.import_module("torch.nn.functional")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    with np.load(npz_path) as d:
        x_arr = d["x"].astype(np.float32)
        e_arr = d["e"].astype(np.float32)
        sim_arr = d["sim"].astype(np.float32)
        yw_arr = d["yw"].astype(np.float32)
        yp_arr = d["yp"].astype(np.float32)
        yt_arr = d["yt"].astype(np.float32)
        ypos_arr = d["ypos"].astype(np.float32)
        ystops_arr = d["ystops"].astype(np.float32)
        mk_arr = d["mk"].astype(np.float32)
        sp_arr = d["split"].astype(np.int32)
        fd_arr = d["fold"].astype(np.int32)
        yr_arr = d["year"].astype(np.int32)

    f_dim = x_arr.shape[-1]
    e_dim = e_arr.shape[-1]
    rec_w = np.exp(-recency_lam * np.maximum(0, 2024 - yr_arr)).astype(np.float32)

    class PairwiseSetBlock(nn.Module):  # type: ignore[misc]
        def __init__(self) -> None:
            super().__init__()
            self.ln1 = nn.LayerNorm(d_model)
            self.qkv = nn.Linear(d_model, d_model * 3)
            self.out_proj = nn.Linear(d_model, d_model)
            self.edge_bias = nn.Sequential(
                nn.Linear(e_dim, 16),
                nn.SiLU(),
                nn.Linear(16, n_heads),
            )
            self.edge_msg = nn.Sequential(
                nn.Linear(e_dim, 24),
                nn.SiLU(),
                nn.Linear(24, d_model),
            )
            self.edge_gamma = nn.Parameter(torch.tensor(0.15))
            self.attn_drop = nn.Dropout(dropout * 0.5)
            self.ln2 = nn.LayerNorm(d_model)
            self.ffn = nn.Sequential(
                nn.Linear(d_model, d_model * 2),
                nn.GELU(),
                nn.Dropout(dropout),
                nn.Linear(d_model * 2, d_model),
                nn.Dropout(dropout * 0.5),
            )

        def forward(self, h: Any, en: Any, mk: Any) -> Any:  # noqa: ANN401
            bsz, n_c, dm = h.shape
            dh = dm // n_heads
            hn = self.ln1(h)
            qkv = self.qkv(hn)
            q, k, v = qkv[..., :dm], qkv[..., dm : 2 * dm], qkv[..., 2 * dm :]
            qh = q.view(bsz, n_c, n_heads, dh).transpose(1, 2)
            kh = k.view(bsz, n_c, n_heads, dh).transpose(1, 2)
            vh = v.view(bsz, n_c, n_heads, dh).transpose(1, 2)
            eb = self.edge_bias(en).permute(0, 3, 1, 2)
            scores = torch.matmul(qh, kh.transpose(-1, -2)) / math.sqrt(float(dh)) + eb
            kpm = (mk < 0.5)[:, None, None, :]
            scores = scores.masked_fill(kpm, -1e9)
            attn_w = self.attn_drop(torch.softmax(scores, dim=-1))
            ctx_a = torch.matmul(attn_w, vh).transpose(1, 2).contiguous().view(bsz, n_c, dm)
            attn_out = self.out_proj(ctx_a)

            m_pair = (mk.unsqueeze(2) * mk.unsqueeze(1)).unsqueeze(-1)
            row_denom = torch.clamp(mk.sum(dim=1, keepdim=True), min=1.0).unsqueeze(-1)
            e_agg = (self.edge_msg(en) * m_pair).sum(dim=2) / row_denom
            h = h + attn_out + self.edge_gamma * e_agg
            return h + self.ffn(self.ln2(h))

    class EvoPairwiseNet(nn.Module):  # type: ignore[misc]
        def __init__(self, use_attention: bool = True) -> None:
            super().__init__()
            self.use_attention = use_attention
            self.in_proj = nn.Sequential(
                nn.Linear(f_dim, d_model),
                nn.LayerNorm(d_model),
                nn.SiLU(),
                nn.Dropout(dropout),
            )
            self.blocks = nn.ModuleList(
                [PairwiseSetBlock() for _ in range(n_blocks)] if use_attention else []
            )
            self.head = nn.Sequential(
                nn.LayerNorm(d_model * 2),
                nn.Linear(d_model * 2, 48),
                nn.SiLU(),
                nn.Dropout(dropout),
                nn.Linear(48, 5),
            )
            self.alpha = nn.Parameter(torch.full((5,), -1.5))

        def forward(self, xn: Any, en: Any, sim_in: Any, mk: Any) -> tuple[Any, Any, Any, Any, Any]:  # noqa: ANN401
            h = self.in_proj(xn)
            for blk in self.blocks:
                h = blk(h, en, mk)
            m_exp = mk.unsqueeze(-1)
            denom = torch.clamp(torch.sum(m_exp, dim=1, keepdim=True), min=1.0)
            pooled = torch.sum(h * m_exp, dim=1, keepdim=True) / denom
            delta = self.head(torch.cat([h, pooled.expand_as(h)], dim=-1))
            gate = torch.sigmoid(self.alpha).view(1, 1, 5)

            sim_pw = torch.clamp(sim_in[:, :, 0], 1e-4, 1.0 - 1e-4)
            sim_pp = torch.clamp(sim_in[:, :, 1], 1e-4, 1.0 - 1e-4)
            sim_pt = torch.clamp(sim_in[:, :, 2], 1e-4, 1.0 - 1e-4)
            sim_ep = sim_in[:, :, 3]
            sim_es = sim_in[:, :, 4]

            w_logits = torch.log(sim_pw) + gate[:, :, 0] * delta[:, :, 0]
            w_logits = torch.where(mk > 0.5, w_logits, torch.full_like(w_logits, -1e9))
            pw = torch.softmax(w_logits, dim=-1)
            pp = torch.sigmoid(torch.logit(sim_pp) + gate[:, :, 1] * delta[:, :, 1])
            pt = torch.sigmoid(torch.logit(sim_pt) + gate[:, :, 2] * delta[:, :, 2])
            ep = torch.clamp(sim_ep + gate[:, :, 3] * delta[:, :, 3] * 2.0, 1.0, 22.0)
            es = torch.clamp(sim_es + gate[:, :, 4] * delta[:, :, 4] * 1.0, 0.0, 3.0)
            return pw, pp, pt, ep, es

    def _fit_one(
        tr_m: np.ndarray,
        va_m: np.ndarray | None,
        seed: int,
        use_attn: bool,
    ) -> tuple[Any, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        torch.manual_seed(seed)
        np.random.seed(seed)
        mk_tr = mk_arr[tr_m] > 0.5
        flat_x = x_arr[tr_m][mk_tr]
        xm = np.mean(flat_x, axis=0, dtype=np.float32)
        xs = np.maximum(np.std(flat_x, axis=0, dtype=np.float32), 1e-4)
        pair_m = (mk_arr[tr_m][:, :, None] * mk_arr[tr_m][:, None, :]) > 0.5
        flat_e = e_arr[tr_m][pair_m]
        em = np.mean(flat_e, axis=0, dtype=np.float32)
        es = np.maximum(np.std(flat_e, axis=0, dtype=np.float32), 1e-4)

        xt = torch.tensor((x_arr[tr_m] - xm) / xs, device=device)
        et = torch.tensor((e_arr[tr_m] - em) / es, device=device)
        st = torch.tensor(sim_arr[tr_m], device=device)
        mt = torch.tensor(mk_arr[tr_m], device=device)
        ywt = torch.tensor(yw_arr[tr_m], device=device)
        ypt = torch.tensor(yp_arr[tr_m], device=device)
        ytt = torch.tensor(yt_arr[tr_m], device=device)
        ypost = torch.tensor(ypos_arr[tr_m], device=device)
        ystt = torch.tensor(ystops_arr[tr_m], device=device)
        rwt = torch.tensor(rec_w[tr_m], device=device)
        # ListNet target from true inverse rank softmax
        rank_tgt = torch.softmax(
            torch.where(mt > 0.5, -ypost / 3.0, torch.full_like(ypost, -1e9)), dim=-1
        )

        if va_m is not None and np.any(va_m):
            xv = torch.tensor((x_arr[va_m] - xm) / xs, device=device)
            ev = torch.tensor((e_arr[va_m] - em) / es, device=device)
            sv = torch.tensor(sim_arr[va_m], device=device)
            mv = torch.tensor(mk_arr[va_m], device=device)
            ywv = torch.tensor(yw_arr[va_m], device=device)
            ypv = torch.tensor(yp_arr[va_m], device=device)
        else:
            xv = ev = sv = mv = ywv = ypv = None

        net = EvoPairwiseNet(use_attention=use_attn).to(device)
        max_ep = 160 if is_prerace else 180
        if va_m is None:
            max_ep = 95 if is_prerace else 110
        opt = torch.optim.AdamW(
            net.parameters(), lr=9e-4 if not is_prerace else 7e-4, weight_decay=weight_decay
        )
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max_ep, eta_min=8e-5)
        best_sc = float("inf")
        best_sd = {k: v.detach().cpu().clone() for k, v in net.state_dict().items()}
        bs = 32 if is_prerace else 64

        for ep in range(max_ep):
            net.train()
            perm = torch.randperm(xt.shape[0], device=device)
            for b0 in range(0, xt.shape[0], bs):
                bi = perm[b0 : b0 + bs]
                opt.zero_grad()
                pw, pp, pt, epos, estops = net(xt[bi], et[bi], st[bi], mt[bi])
                rw_b = rwt[bi] / torch.clamp(rwt[bi].mean(), min=1e-4)
                l_win = -torch.mean(
                    rw_b * torch.sum(ywt[bi] * torch.log(torch.clamp(pw, 1e-6, 1.0)), dim=1)
                )
                rw_2d = rw_b.unsqueeze(1) * mt[bi]
                denom_m = torch.clamp(torch.sum(rw_2d), min=1.0)
                l_pod = (
                    torch.sum(f_mod.binary_cross_entropy(pp, ypt[bi], reduction="none") * rw_2d)
                    / denom_m
                )
                l_pts = (
                    torch.sum(f_mod.binary_cross_entropy(pt, ytt[bi], reduction="none") * rw_2d)
                    / denom_m
                )
                l_pos = torch.sum(((epos - ypost[bi]) / 10.0) ** 2 * rw_2d) / denom_m
                l_stp = (
                    torch.sum(f_mod.smooth_l1_loss(estops, ystt[bi], reduction="none") * rw_2d)
                    / denom_m
                )
                rk_pred = torch.softmax(
                    torch.where(mt[bi] > 0.5, -epos / 3.0, torch.full_like(epos, -1e9)), dim=-1
                )
                l_rank = -torch.mean(
                    rw_b
                    * torch.sum(rank_tgt[bi] * torch.log(torch.clamp(rk_pred, 1e-6, 1.0)), dim=1)
                )
                loss = (
                    l_win + 1.4 * l_pod + 0.35 * l_pts + 0.12 * l_pos + 0.10 * l_stp + 0.12 * l_rank
                )
                loss.backward()
                torch.nn.utils.clip_grad_norm_(net.parameters(), 2.0)
                opt.step()
            sched.step()

            if xv is not None and (ep % 5 == 4 or ep == max_ep - 1):
                net.eval()
                with torch.no_grad():
                    pw_v, pp_v, _, _, _ = net(xv, ev, sv, mv)
                    vl_w = -torch.mean(
                        torch.sum(ywv * torch.log(torch.clamp(pw_v, 1e-6, 1.0)), dim=1)
                    )
                    vl_p = torch.sum(((pp_v - ypv) ** 2) * mv) / torch.sum(mv)
                    sc = float(vl_w.item() + 10.0 * vl_p.item())
                if sc < best_sc:
                    best_sc = sc
                    best_sd = {k: v.detach().cpu().clone() for k, v in net.state_dict().items()}

        if va_m is not None:
            net.load_state_dict({k: v.to(device) for k, v in best_sd.items()})
        net.eval()
        return net, xm, xs, em, es

    def _eval_one(
        net: Any,  # noqa: ANN401
        xm: np.ndarray,
        xs: np.ndarray,
        em: np.ndarray,
        es: np.ndarray,
        ev_m: np.ndarray,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        net.eval()
        with torch.no_grad():
            xe = torch.tensor((x_arr[ev_m] - xm) / xs, device=device)
            ee = torch.tensor((e_arr[ev_m] - em) / es, device=device)
            se = torch.tensor(sim_arr[ev_m], device=device)
            me = torch.tensor(mk_arr[ev_m], device=device)
            pw, pp, pt, ep, estp = net(xe, ee, se, me)
            return (
                pw.cpu().numpy(),
                pp.cpu().numpy(),
                pt.cpu().numpy(),
                ep.cpu().numpy(),
                estp.cpu().numpy(),
            )

    tr_mask = sp_arr == 0
    h25_mask = sp_arr == 1
    h26_mask = sp_arr == 2
    tr_idx = np.nonzero(tr_mask)[0]

    arch_results: dict[str, Any] = {}
    oof_store: dict[str, tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]] = {}
    h25_store: dict[str, tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]] = {}
    h26_store: dict[str, tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]] = {}

    for arch_name, use_attn in (("EvoPairwiseSetTransformer", True), ("DeepSetsPairwise", False)):
        oof_pw = np.zeros_like(yw_arr[tr_mask])
        oof_pp = np.zeros_like(oof_pw)
        oof_pt = np.zeros_like(oof_pw)
        oof_ep = np.zeros_like(oof_pw)
        oof_es = np.zeros_like(oof_pw)
        for f_id in range(5):
            m_t = tr_mask & (fd_arr != f_id)
            m_v = tr_mask & (fd_arr == f_id)
            if not np.any(m_v):
                continue
            loc = fd_arr[tr_idx] == f_id
            for sd in seeds:
                nf, xm, xs, em, es = _fit_one(m_t, m_v, sd, use_attn)
                pw, pp, pt, ep, estp = _eval_one(nf, xm, xs, em, es, m_v)
                oof_pw[loc] += pw / len(seeds)
                oof_pp[loc] += pp / len(seeds)
                oof_pt[loc] += pt / len(seeds)
                oof_ep[loc] += ep / len(seeds)
                oof_es[loc] += estp / len(seeds)

        p25 = [np.zeros_like(yw_arr[h25_mask]) for _ in range(5)]
        p26 = [np.zeros_like(yw_arr[h26_mask]) for _ in range(5)]
        full_nets: list[Any] = []
        xm_f = xs_f = em_f = es_f = np.zeros(1, dtype=np.float32)
        for sd in seeds:
            nf, xm_f, xs_f, em_f, es_f = _fit_one(tr_mask, None, sd, use_attn)
            full_nets.append(nf)
            o25 = _eval_one(nf, xm_f, xs_f, em_f, es_f, h25_mask)
            o26 = _eval_one(nf, xm_f, xs_f, em_f, es_f, h26_mask)
            for k_i in range(5):
                p25[k_i] += o25[k_i] / len(seeds)
                p26[k_i] += o26[k_i] / len(seeds)

        oof_store[arch_name] = (oof_pw, oof_pp, oof_pt, oof_ep, oof_es)
        h25_store[arch_name] = (p25[0], p25[1], p25[2], p25[3], p25[4])
        h26_store[arch_name] = (p26[0], p26[1], p26[2], p26[3], p26[4])

        arch_results[arch_name] = {
            "cv": _eval_snap_metrics(
                oof_pw,
                oof_pp,
                oof_pt,
                oof_ep,
                oof_es,
                yw_arr[tr_mask],
                yp_arr[tr_mask],
                yt_arr[tr_mask],
                ypos_arr[tr_mask],
                ystops_arr[tr_mask],
                mk_arr[tr_mask],
            ),
            "h25": _eval_snap_metrics(
                p25[0],
                p25[1],
                p25[2],
                p25[3],
                p25[4],
                yw_arr[h25_mask],
                yp_arr[h25_mask],
                yt_arr[h25_mask],
                ypos_arr[h25_mask],
                ystops_arr[h25_mask],
                mk_arr[h25_mask],
            ),
            "h26": _eval_snap_metrics(
                p26[0],
                p26[1],
                p26[2],
                p26[3],
                p26[4],
                yw_arr[h26_mask],
                yp_arr[h26_mask],
                yt_arr[h26_mask],
                ypos_arr[h26_mask],
                ystops_arr[h26_mask],
                mk_arr[h26_mask],
            ),
        }
        print(
            f"  [{arch_name}] CV={arch_results[arch_name]['cv']} | "
            f"h25={arch_results[arch_name]['h25']} | h26={arch_results[arch_name]['h26']}",
            flush=True,
        )

        if use_attn:
            sd_np: dict[str, Any] = {
                "n_models": np.asarray(len(full_nets), dtype=np.int32),
                "n_blocks": np.asarray(n_blocks, dtype=np.int32),
                "n_heads": np.asarray(n_heads, dtype=np.int32),
                "xm": xm_f,
                "xs": xs_f,
                "em": em_f,
                "es": es_f,
            }
            for idx_m, mod in enumerate(full_nets):
                for k, v in mod.state_dict().items():
                    sd_np[f"m{idx_m}_{k}"] = v.detach().cpu().numpy().astype(np.float32)
            weights_out.parent.mkdir(parents=True, exist_ok=True)
            savez_fn = cast("Any", np.savez_compressed)
            savez_fn(weights_out, **sd_np)
            bundle = PairwiseSetTransformerBundle.load(weights_out)
            if bundle is None:
                raise RuntimeError(f"Failed reloading {weights_out}")
            # Verify Pure-NumPy inference against CPU FP32 PyTorch (ROCm SDPA can differ by ~5e-4).
            h25_idx = np.nonzero(h25_mask)[0][:64]
            cpu_pw = np.zeros((len(h25_idx), x_arr.shape[1]), dtype=np.float32)
            cpu_pp = np.zeros_like(cpu_pw)
            with torch.no_grad():
                xc = torch.tensor((x_arr[h25_idx] - xm_f) / xs_f, dtype=torch.float32)
                ec = torch.tensor((e_arr[h25_idx] - em_f) / es_f, dtype=torch.float32)
                sc_t = torch.tensor(sim_arr[h25_idx], dtype=torch.float32)
                mc = torch.tensor(mk_arr[h25_idx], dtype=torch.float32)
                for mod in full_nets:
                    mod_cpu = mod.to("cpu")
                    mw, mp, _, _, _ = mod_cpu(xc, ec, sc_t, mc)
                    cpu_pw += mw.numpy() / len(full_nets)
                    cpu_pp += mp.numpy() / len(full_nets)
            np_chk = bundle.predict_snapshot(
                x_arr[h25_idx], e_arr[h25_idx], sim_arr[h25_idx], mk_arr[h25_idx]
            )
            act_chk = mk_arr[h25_idx] > 0.5
            diff_w = float(np.max(np.abs(np_chk[0][act_chk] - cpu_pw[act_chk])))
            diff_p = float(np.max(np.abs(np_chk[1][act_chk] - cpu_pp[act_chk])))
            print(
                f"  Saved Pure-NumPy -> {weights_out} "
                f"(CPU FP32 parity win={diff_w:.2e}, pod={diff_p:.2e})",
                flush=True,
            )
            if diff_w > 1e-4 or diff_p > 1e-4:
                raise RuntimeError(f"NumPy parity exceeded 1e-4: win={diff_w}, pod={diff_p}")

    sim_m = {
        "cv": _eval_snap_metrics(
            sim_arr[tr_mask, :, 0],
            sim_arr[tr_mask, :, 1],
            sim_arr[tr_mask, :, 2],
            sim_arr[tr_mask, :, 3],
            sim_arr[tr_mask, :, 4],
            yw_arr[tr_mask],
            yp_arr[tr_mask],
            yt_arr[tr_mask],
            ypos_arr[tr_mask],
            ystops_arr[tr_mask],
            mk_arr[tr_mask],
        ),
        "h25": _eval_snap_metrics(
            sim_arr[h25_mask, :, 0],
            sim_arr[h25_mask, :, 1],
            sim_arr[h25_mask, :, 2],
            sim_arr[h25_mask, :, 3],
            sim_arr[h25_mask, :, 4],
            yw_arr[h25_mask],
            yp_arr[h25_mask],
            yt_arr[h25_mask],
            ypos_arr[h25_mask],
            ystops_arr[h25_mask],
            mk_arr[h25_mask],
        ),
        "h26": _eval_snap_metrics(
            sim_arr[h26_mask, :, 0],
            sim_arr[h26_mask, :, 1],
            sim_arr[h26_mask, :, 2],
            sim_arr[h26_mask, :, 3],
            sim_arr[h26_mask, :, 4],
            yw_arr[h26_mask],
            yp_arr[h26_mask],
            yt_arr[h26_mask],
            ypos_arr[h26_mask],
            ystops_arr[h26_mask],
            mk_arr[h26_mask],
        ),
    }

    # Optimize simple Sim20 + EvoPairwise blend on <=2024 OOF ONLY!
    evo_oof = oof_store["EvoPairwiseSetTransformer"]
    evo_25 = h25_store["EvoPairwiseSetTransformer"]
    evo_26 = h26_store["EvoPairwiseSetTransformer"]

    def _fit_best_w(idx_col: int, target_arr: np.ndarray, is_win: bool = False) -> float:
        best_w = 0.5
        best_loss = float("inf")
        s_col = sim_arr[tr_mask, :, idx_col]
        n_col = evo_oof[idx_col]
        mk_tr = mk_arr[tr_mask]
        for w_c in np.linspace(0.0, 1.0, 21):
            mix = (1.0 - w_c) * s_col + w_c * n_col
            if is_win:
                ls = []
                for i in range(mix.shape[0]):
                    m = mk_tr[i] > 0.5
                    if not np.any(m) or float(np.sum(target_arr[i, m])) < 0.5:
                        continue
                    pi = np.maximum(mix[i, m], 1e-6)
                    pi = pi / float(np.sum(pi))
                    ls.append(-math.log(max(float(pi[int(np.argmax(target_arr[i, m]))]), 1e-6)))
                val = float(np.mean(ls))
            else:
                m_a = mk_tr > 0.5
                val = float(np.mean((mix[m_a] - target_arr[m_a]) ** 2))
            if val < best_loss:
                best_loss = val
                best_w = float(w_c)
        return best_w

    w_win = _fit_best_w(0, yw_arr[tr_mask], is_win=True)
    w_pod = _fit_best_w(1, yp_arr[tr_mask])
    w_pts = _fit_best_w(2, yt_arr[tr_mask])
    w_stp = _fit_best_w(4, ystops_arr[tr_mask])
    blend_cfg = {
        "w_nn": round(w_win, 3),
        "w_pod_nn": round(w_pod, 3),
        "w_pts_nn": round(w_pts, 3),
        "w_stops_nn": round(w_stp, 3),
    }

    def _apply_b(sim_s: np.ndarray, nn_s: tuple[np.ndarray, ...]) -> tuple[np.ndarray, ...]:
        return (
            (1.0 - w_win) * sim_s[:, :, 0] + w_win * nn_s[0],
            (1.0 - w_pod) * sim_s[:, :, 1] + w_pod * nn_s[1],
            (1.0 - w_pts) * sim_s[:, :, 2] + w_pts * nn_s[2],
            (1.0 - w_win) * sim_s[:, :, 3] + w_win * nn_s[3],
            (1.0 - w_stp) * sim_s[:, :, 4] + w_stp * nn_s[4],
        )

    b_cv = _apply_b(sim_arr[tr_mask], evo_oof)
    b_25 = _apply_b(sim_arr[h25_mask], evo_25)
    b_26 = _apply_b(sim_arr[h26_mask], evo_26)
    blend_res = {
        "weights": blend_cfg,
        "cv": _eval_snap_metrics(
            *b_cv,
            yw_arr[tr_mask],
            yp_arr[tr_mask],
            yt_arr[tr_mask],
            ypos_arr[tr_mask],
            ystops_arr[tr_mask],
            mk_arr[tr_mask],
        ),
        "h25": _eval_snap_metrics(
            *b_25,
            yw_arr[h25_mask],
            yp_arr[h25_mask],
            yt_arr[h25_mask],
            ypos_arr[h25_mask],
            ystops_arr[h25_mask],
            mk_arr[h25_mask],
        ),
        "h26": _eval_snap_metrics(
            *b_26,
            yw_arr[h26_mask],
            yp_arr[h26_mask],
            yt_arr[h26_mask],
            ypos_arr[h26_mask],
            ystops_arr[h26_mask],
            mk_arr[h26_mask],
        ),
    }

    # Also save OOF / holdout NN predictions cleanly alongside npz report for meta-stacking checks
    return {
        "sim20_oof": sim_m,
        "architectures": arch_results,
        "oof_blend": blend_res,
        "oof_pred_npz": {
            "oof": evo_oof,
            "h25": evo_25,
            "h26": evo_26,
        },
    }


def run_gpu_training_v4(
    *,
    mid_npz: Path = DEFAULT_MID_NPZ,
    pre_npz: Path = DEFAULT_PRE_NPZ,
    mid_weights: Path = DEFAULT_MID_WEIGHTS,
    pre_weights: Path = DEFAULT_PRE_WEIGHTS,
    meta_json: Path = DEFAULT_META_JSON,
    out_report: Path = DEFAULT_REPORT_PATH,
) -> dict[str, Any]:
    """Train both Mid-Race and Pre-Race Pairwise Set-Transformers on RX 6800 XT GPU."""
    print("=== Training Mid-Race EvoPairwiseSetTransformerV4 vs DeepSetsPairwise ===", flush=True)
    mid_res = _train_pairwise_suite_on_npz(
        mid_npz,
        mid_weights,
        is_prerace=False,
        d_model=80,
        n_blocks=2,
        n_heads=4,
        weight_decay=8e-2,
        dropout=0.22,
        recency_lam=0.25,
        seeds=(11, 29, 47, 73, 101),
    )

    print("\n=== Training Lap-0 PreRacePairwiseSetTransformerV4 ===", flush=True)
    pre_res = _train_pairwise_suite_on_npz(
        pre_npz,
        pre_weights,
        is_prerace=True,
        d_model=64,
        n_blocks=1,
        n_heads=4,
        weight_decay=0.12,
        dropout=0.25,
        recency_lam=0.35,
        seeds=(11, 29, 47, 73, 101),
    )

    meta_payload = {
        "schema_version": "4.0.0",
        "midrace": mid_res["oof_blend"]["weights"],
        "prerace": pre_res["oof_blend"]["weights"],
    }
    meta_json.parent.mkdir(parents=True, exist_ok=True)
    meta_json.write_text(json.dumps(meta_payload, indent=2), encoding="utf-8")

    # Save OOF / h25 / h26 predictions to lightweight cache for GBDT meta-stacker check
    pred_cache = mid_npz.parent / "neural_v4_preds_cache.npz"
    savez_fn = cast("Any", np.savez_compressed)
    m_o, m_25, m_26 = (
        mid_res["oof_pred_npz"]["oof"],
        mid_res["oof_pred_npz"]["h25"],
        mid_res["oof_pred_npz"]["h26"],
    )
    p_o, p_25, p_26 = (
        pre_res["oof_pred_npz"]["oof"],
        pre_res["oof_pred_npz"]["h25"],
        pre_res["oof_pred_npz"]["h26"],
    )
    savez_fn(
        pred_cache,
        mid_oof_pw=m_o[0],
        mid_oof_pp=m_o[1],
        mid_oof_pt=m_o[2],
        mid_oof_ep=m_o[3],
        mid_oof_es=m_o[4],
        mid_25_pw=m_25[0],
        mid_25_pp=m_25[1],
        mid_25_pt=m_25[2],
        mid_25_ep=m_25[3],
        mid_25_es=m_25[4],
        mid_26_pw=m_26[0],
        mid_26_pp=m_26[1],
        mid_26_pt=m_26[2],
        mid_26_ep=m_26[3],
        mid_26_es=m_26[4],
        pre_oof_pw=p_o[0],
        pre_oof_pp=p_o[1],
        pre_oof_pt=p_o[2],
        pre_oof_ep=p_o[3],
        pre_oof_es=p_o[4],
        pre_25_pw=p_25[0],
        pre_25_pp=p_25[1],
        pre_25_pt=p_25[2],
        pre_25_ep=p_25[3],
        pre_25_es=p_25[4],
        pre_26_pw=p_26[0],
        pre_26_pp=p_26[1],
        pre_26_pt=p_26[2],
        pre_26_ep=p_26[3],
        pre_26_es=p_26[4],
    )

    rep = {
        "schema_version": "4.0.0",
        "midrace": {k: v for k, v in mid_res.items() if k != "oof_pred_npz"},
        "prerace": {k: v for k, v in pre_res.items() if k != "oof_pred_npz"},
    }
    out_report.parent.mkdir(parents=True, exist_ok=True)
    out_report.write_text(json.dumps(rep, indent=2), encoding="utf-8")
    print(f"\nSaved v4 GPU report -> {out_report} and meta weights -> {meta_json}", flush=True)
    return rep


def run_gbdt_meta_benchmark(
    *,
    mid_npz: Path = DEFAULT_MID_NPZ,
    pre_npz: Path = DEFAULT_PRE_NPZ,
    meta_json: Path = DEFAULT_META_JSON,
    out_report: Path = DEFAULT_REPORT_PATH,
) -> dict[str, Any]:
    """Train FieldRankGBDT (Cat+XGB+LGB) & test 3-way OOF stacking strictly inside <=2024."""
    import catboost as cb  # type: ignore[import-untyped]
    from lightgbm.sklearn import LGBMClassifier, LGBMRegressor
    from threadpoolctl import threadpool_limits
    from xgboost.sklearn import XGBClassifier, XGBRegressor

    pred_cache = mid_npz.parent / "neural_v4_preds_cache.npz"
    if not pred_cache.is_file():
        raise FileNotFoundError(f"Run --train-gpu first to generate {pred_cache}")

    pc = np.load(pred_cache)
    rep = json.loads(out_report.read_text(encoding="utf-8")) if out_report.is_file() else {}

    def _eval_one_task(npz_p: Path, prefix: str, pkl_out: Path) -> dict[str, Any]:
        with np.load(npz_p) as d:
            x_arr, sim_arr = d["x"].astype(np.float32), d["sim"].astype(np.float32)
            yw, yp, yt, ypos, ystp, mk = (
                d["yw"].astype(np.float32),
                d["yp"].astype(np.float32),
                d["yt"].astype(np.float32),
                d["ypos"].astype(np.float32),
                d["ystops"].astype(np.float32),
                d["mk"].astype(np.float32),
            )
            sp, fd = d["split"].astype(np.int32), d["fold"].astype(np.int32)

        def _flat(
            sp_id: int,
        ) -> tuple[
            np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray
        ]:
            sm = sp == sp_id
            xs_list, yw_l, yp_l, yt_l, yst_l, f_l, s_l = [], [], [], [], [], [], []
            for r_i in np.nonzero(sm)[0]:
                m = mk[r_i] > 0.5
                xr = x_arr[r_i, m]
                # Add within-race rank summary features for tree models
                ctx_mean = np.mean(xr, axis=0, keepdims=True)
                xs_list.append(np.hstack([xr, xr[:, :6] - ctx_mean[:, :6]]))
                yw_l.append(yw[r_i, m])
                yp_l.append(yp[r_i, m])
                yt_l.append(yt[r_i, m])
                yst_l.append(ystp[r_i, m])
                f_l.append(np.full(int(np.sum(m)), fd[r_i], dtype=np.int32))
                s_l.append(np.full(int(np.sum(m)), r_i, dtype=np.int32))
            return (
                np.vstack(xs_list),
                np.concatenate(yw_l),
                np.concatenate(yp_l),
                np.concatenate(yt_l),
                np.concatenate(yst_l),
                np.concatenate(f_l),
                np.concatenate(s_l),
            )

        x0, w0, p0, t0, s0, f0, snap0 = _flat(0)
        x1, _, _, _, _, _, snap1 = _flat(1)
        x2, _, _, _, _, _, snap2 = _flat(2)

        def _fit_predict_bin(
            y_tr: np.ndarray,
        ) -> tuple[np.ndarray, np.ndarray, np.ndarray, list[Any]]:
            oof = np.zeros(len(y_tr), dtype=float)
            yi = y_tr.astype(int)
            with threadpool_limits(limits=1):
                for fid in range(5):
                    tr_i = f0 != fid
                    va_i = f0 == fid
                    m_x = XGBClassifier(
                        max_depth=3,
                        min_child_weight=15,
                        learning_rate=0.04,
                        n_estimators=120,
                        reg_lambda=6.0,
                        subsample=0.8,
                        colsample_bytree=0.8,
                        eval_metric="logloss",
                        random_state=42,
                        n_jobs=4,
                    )
                    m_l = LGBMClassifier(
                        max_depth=3,
                        num_leaves=7,
                        min_child_samples=25,
                        learning_rate=0.04,
                        n_estimators=120,
                        reg_lambda=6.0,
                        subsample=0.8,
                        colsample_bytree=0.8,
                        random_state=42,
                        n_jobs=4,
                        verbosity=-1,
                    )
                    m_c = cb.CatBoostClassifier(
                        depth=4,
                        l2_leaf_reg=8.0,
                        learning_rate=0.04,
                        iterations=140,
                        random_seed=42,
                        thread_count=4,
                        verbose=0,
                    )
                    m_x.fit(x0[tr_i], yi[tr_i])
                    m_l.fit(x0[tr_i], yi[tr_i])
                    m_c.fit(x0[tr_i], yi[tr_i])
                    oof[va_i] = (
                        np.asarray(m_x.predict_proba(x0[va_i]), dtype=float)[:, 1]
                        + np.asarray(m_l.predict_proba(x0[va_i]), dtype=float)[:, 1]
                        + np.asarray(m_c.predict_proba(x0[va_i]), dtype=float)[:, 1]
                    ) / 3.0
                fx = XGBClassifier(
                    max_depth=3,
                    min_child_weight=15,
                    learning_rate=0.04,
                    n_estimators=120,
                    reg_lambda=6.0,
                    subsample=0.8,
                    colsample_bytree=0.8,
                    eval_metric="logloss",
                    random_state=42,
                    n_jobs=4,
                ).fit(x0, yi)
                fl = LGBMClassifier(
                    max_depth=3,
                    num_leaves=7,
                    min_child_samples=25,
                    learning_rate=0.04,
                    n_estimators=120,
                    reg_lambda=6.0,
                    subsample=0.8,
                    colsample_bytree=0.8,
                    random_state=42,
                    n_jobs=4,
                    verbosity=-1,
                ).fit(x0, yi)
                fc_m = cb.CatBoostClassifier(
                    depth=4,
                    l2_leaf_reg=8.0,
                    learning_rate=0.04,
                    iterations=140,
                    random_seed=42,
                    thread_count=4,
                    verbose=0,
                ).fit(x0, yi)
                p_25 = (
                    np.asarray(fx.predict_proba(x1), dtype=float)[:, 1]
                    + np.asarray(fl.predict_proba(x1), dtype=float)[:, 1]
                    + np.asarray(fc_m.predict_proba(x1), dtype=float)[:, 1]
                ) / 3.0
                p_26 = (
                    np.asarray(fx.predict_proba(x2), dtype=float)[:, 1]
                    + np.asarray(fl.predict_proba(x2), dtype=float)[:, 1]
                    + np.asarray(fc_m.predict_proba(x2), dtype=float)[:, 1]
                ) / 3.0
            return oof, p_25, p_26, [fx, fl, fc_m]

        def _fit_predict_reg(
            y_tr: np.ndarray,
        ) -> tuple[np.ndarray, np.ndarray, np.ndarray, list[Any]]:
            oof = np.zeros(len(y_tr), dtype=float)
            with threadpool_limits(limits=1):
                for fid in range(5):
                    tr_i = f0 != fid
                    va_i = f0 == fid
                    rx = XGBRegressor(
                        max_depth=3,
                        min_child_weight=15,
                        learning_rate=0.04,
                        n_estimators=120,
                        reg_lambda=6.0,
                        subsample=0.8,
                        random_state=42,
                        n_jobs=4,
                    ).fit(x0[tr_i], y_tr[tr_i])
                    rl = LGBMRegressor(
                        max_depth=3,
                        num_leaves=7,
                        min_child_samples=25,
                        learning_rate=0.04,
                        n_estimators=120,
                        reg_lambda=6.0,
                        subsample=0.8,
                        random_state=42,
                        n_jobs=4,
                        verbosity=-1,
                    ).fit(x0[tr_i], y_tr[tr_i])
                    oof[va_i] = 0.5 * rx.predict(x0[va_i]) + 0.5 * rl.predict(x0[va_i])
                fx = XGBRegressor(
                    max_depth=3,
                    min_child_weight=15,
                    learning_rate=0.04,
                    n_estimators=120,
                    reg_lambda=6.0,
                    subsample=0.8,
                    random_state=42,
                    n_jobs=4,
                ).fit(x0, y_tr)
                fl = LGBMRegressor(
                    max_depth=3,
                    num_leaves=7,
                    min_child_samples=25,
                    learning_rate=0.04,
                    n_estimators=120,
                    reg_lambda=6.0,
                    subsample=0.8,
                    random_state=42,
                    n_jobs=4,
                    verbosity=-1,
                ).fit(x0, y_tr)
            return (
                oof,
                0.5 * fx.predict(x1) + 0.5 * fl.predict(x1),
                0.5 * fx.predict(x2) + 0.5 * fl.predict(x2),
                [fx, fl],
            )

        gw_0, gw_1, gw_2, m_w = _fit_predict_bin(w0)
        gp_0, gp_1, gp_2, m_p = _fit_predict_bin(p0)
        gt_0, gt_1, gt_2, m_t = _fit_predict_bin(t0)
        gs_0, gs_1, gs_2, m_s = _fit_predict_reg(s0)

        def _unflat(
            sp_id: int,
            snap_idx: np.ndarray,
            vw: np.ndarray,
            vp: np.ndarray,
            vt: np.ndarray,
            vs: np.ndarray,
        ) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
            sm = sp == sp_id
            n_s = int(np.sum(sm))
            pw_m = np.zeros((n_s, MAX_CARS), dtype=np.float32)
            pp_m = np.zeros_like(pw_m)
            pt_m = np.zeros_like(pw_m)
            ps_m = np.zeros_like(pw_m)
            glob_indices = np.nonzero(sm)[0]
            loc_by_g = {int(g): idx for idx, g in enumerate(glob_indices)}
            pos_cursor: dict[int, int] = {}
            for k_row in range(len(snap_idx)):
                g = int(snap_idx[k_row])
                li = loc_by_g[g]
                ci = pos_cursor.get(li, 0)
                while ci < MAX_CARS and mk[g, ci] < 0.5:
                    ci += 1
                if ci < MAX_CARS:
                    pw_m[li, ci] = vw[k_row]
                    pp_m[li, ci] = vp[k_row]
                    pt_m[li, ci] = vt[k_row]
                    ps_m[li, ci] = vs[k_row]
                    pos_cursor[li] = ci + 1
            for li in range(n_s):
                g = glob_indices[li]
                m = mk[g] > 0.5
                s_w = float(np.sum(pw_m[li, m]))
                if s_w > 1e-9:
                    pw_m[li, m] /= s_w
            return pw_m, pp_m, pt_m, ps_m

        ug0 = _unflat(0, snap0, gw_0, gp_0, gt_0, gs_0)
        ug1 = _unflat(1, snap1, gw_1, gp_1, gt_1, gs_1)
        ug2 = _unflat(2, snap2, gw_2, gp_2, gt_2, gs_2)

        nn_oof = (
            pc[f"{prefix}_oof_pw"],
            pc[f"{prefix}_oof_pp"],
            pc[f"{prefix}_oof_pt"],
            pc[f"{prefix}_oof_ep"],
            pc[f"{prefix}_oof_es"],
        )
        nn_25 = (
            pc[f"{prefix}_25_pw"],
            pc[f"{prefix}_25_pp"],
            pc[f"{prefix}_25_pt"],
            pc[f"{prefix}_25_ep"],
            pc[f"{prefix}_25_es"],
        )
        nn_26 = (
            pc[f"{prefix}_26_pw"],
            pc[f"{prefix}_26_pp"],
            pc[f"{prefix}_26_pt"],
            pc[f"{prefix}_26_ep"],
            pc[f"{prefix}_26_es"],
        )

        m0 = sp == 0
        m1 = sp == 1
        m2 = sp == 2

        gbdt_metrics = {
            "cv": _eval_snap_metrics(
                ug0[0],
                ug0[1],
                ug0[2],
                sim_arr[m0, :, 3],
                ug0[3],
                yw[m0],
                yp[m0],
                yt[m0],
                ypos[m0],
                ystp[m0],
                mk[m0],
            ),
            "h25": _eval_snap_metrics(
                ug1[0],
                ug1[1],
                ug1[2],
                sim_arr[m1, :, 3],
                ug1[3],
                yw[m1],
                yp[m1],
                yt[m1],
                ypos[m1],
                ystp[m1],
                mk[m1],
            ),
            "h26": _eval_snap_metrics(
                ug2[0],
                ug2[1],
                ug2[2],
                sim_arr[m2, :, 3],
                ug2[3],
                yw[m2],
                yp[m2],
                yt[m2],
                ypos[m2],
                ystp[m2],
                mk[m2],
            ),
        }

        sim_for_stack = sim_arr.copy()
        cal_path = mid_npz.parent / "sim_calibration.json"
        if prefix == "pre" and cal_path.is_file():
            from f1_core.sim.grid import (
                SimCalibrationParams,
                apply_binary_temp,
                apply_win_calibration,
            )

            cal_p = SimCalibrationParams.model_validate_json(cal_path.read_text(encoding="utf-8"))
            if (
                cal_p.hist_grid_win_prior is not None
                and cal_p.hist_grid_pod_prior is not None
                and cal_p.hist_grid_pts_prior is not None
                and cal_p.hist_grid_exp_pos is not None
            ):
                hw = np.asarray(cal_p.hist_grid_win_prior, dtype=float)
                hp = np.asarray(cal_p.hist_grid_pod_prior, dtype=float)
                hk = np.asarray(cal_p.hist_grid_pts_prior, dtype=float)
                he = np.asarray(cal_p.hist_grid_exp_pos, dtype=float)
                b_h = float(cal_p.prerace_hist_blend)
                for r_idx in range(sim_for_stack.shape[0]):
                    mm_r = mk[r_idx] > 0.5
                    n_c = int(np.sum(mm_r))
                    if n_c == 0:
                        continue
                    g_idx = [min(k, 19) for k in range(n_c)]
                    pw_c = apply_win_calibration(
                        sim_for_stack[r_idx, mm_r, 0],
                        temp=cal_p.prerace_win_temp,
                        smooth_eps=cal_p.prerace_win_eps,
                    )
                    pp_c = apply_binary_temp(
                        sim_for_stack[r_idx, mm_r, 1], temp=cal_p.prerace_pod_temp
                    )
                    pt_c = apply_binary_temp(
                        sim_for_stack[r_idx, mm_r, 2], temp=cal_p.prerace_pts_temp
                    )
                    hw_r = hw[g_idx]
                    hw_r = hw_r / max(float(np.sum(hw_r)), 1e-8)
                    sim_for_stack[r_idx, mm_r, 0] = (1.0 - b_h) * pw_c + b_h * hw_r
                    sim_for_stack[r_idx, mm_r, 1] = (1.0 - b_h) * pp_c + b_h * hp[g_idx]
                    sim_for_stack[r_idx, mm_r, 2] = (1.0 - b_h) * pt_c + b_h * hk[g_idx]
                    sim_for_stack[r_idx, mm_r, 3] = (1.0 - b_h) * sim_for_stack[
                        r_idx, mm_r, 3
                    ] + b_h * he[g_idx]

        # Optimize 3-way OOF convex weights (sim, nn, gbdt) strictly inside <=2024 OOF
        def _opt3(
            col_sim: int,
            col_nn: int,
            col_g: int,
            tgt: np.ndarray,
            *,
            is_win: bool = False,
            use_mae: bool = False,
        ) -> tuple[float, float, float]:
            best = (0.33, 0.34, 0.33)
            best_v = float("inf")
            for w_s in np.linspace(0.0, 0.9, 10):
                for w_n in np.linspace(0.0, 1.0 - w_s, 10):
                    w_g = max(0.0, 1.0 - w_s - w_n)
                    mix = (
                        w_s * sim_for_stack[m0, :, col_sim]
                        + w_n * nn_oof[col_nn]
                        + w_g * ug0[col_g]
                    )
                    if is_win:
                        ls = []
                        for i in range(mix.shape[0]):
                            mm = mk[m0][i] > 0.5
                            if not np.any(mm) or float(np.sum(tgt[i, mm])) < 0.5:
                                continue
                            pi = np.maximum(mix[i, mm], 1e-6)
                            pi = pi / float(np.sum(pi))
                            ls.append(-math.log(max(float(pi[int(np.argmax(tgt[i, mm]))]), 1e-6)))
                        val = float(np.mean(ls))
                    elif use_mae:
                        mm_a = mk[m0] > 0.5
                        val = float(np.mean(np.abs(mix[mm_a] - tgt[mm_a])))
                    else:
                        mm_a = mk[m0] > 0.5
                        val = float(np.mean((mix[mm_a] - tgt[mm_a]) ** 2))
                    if val < best_v:
                        best_v = val
                        best = (float(w_s), float(w_n), float(w_g))
            return best

        ww = _opt3(0, 0, 0, yw[m0], is_win=True)
        wp = _opt3(1, 1, 1, yp[m0])
        wt = _opt3(2, 2, 2, yt[m0])
        ws = _opt3(4, 4, 3, ystp[m0], use_mae=True)

        def _mix3(
            ss: np.ndarray, ns: tuple[np.ndarray, ...], gs: tuple[np.ndarray, ...]
        ) -> tuple[np.ndarray, ...]:
            return (
                ww[0] * ss[:, :, 0] + ww[1] * ns[0] + ww[2] * gs[0],
                wp[0] * ss[:, :, 1] + wp[1] * ns[1] + wp[2] * gs[1],
                wt[0] * ss[:, :, 2] + wt[1] * ns[2] + wt[2] * gs[2],
                (1.0 - ww[1]) * ss[:, :, 3] + ww[1] * ns[3],
                ws[0] * ss[:, :, 4] + ws[1] * ns[4] + ws[2] * gs[3],
            )

        t0_m = _eval_snap_metrics(
            *_mix3(sim_for_stack[m0], nn_oof, ug0),
            yw[m0],
            yp[m0],
            yt[m0],
            ypos[m0],
            ystp[m0],
            mk[m0],
        )
        t1_m = _eval_snap_metrics(
            *_mix3(sim_for_stack[m1], nn_25, ug1),
            yw[m1],
            yp[m1],
            yt[m1],
            ypos[m1],
            ystp[m1],
            mk[m1],
        )
        t2_m = _eval_snap_metrics(
            *_mix3(sim_for_stack[m2], nn_26, ug2),
            yw[m2],
            yp[m2],
            yt[m2],
            ypos[m2],
            ystp[m2],
            mk[m2],
        )

        # Promote GBDT component ONLY if 3-way beats 2-way Sim+NN on <=2024 CV WinLL
        two_cv_win = float(
            rep.get(prefix.replace("mid", "midrace").replace("pre", "prerace"), {})
            .get("oof_blend", {})
            .get("cv", {})
            .get("win_ll", 9.9)
        )
        promote_gbdt = t0_m["win_ll"] < two_cv_win - 0.002
        if promote_gbdt:
            pkl_out.parent.mkdir(parents=True, exist_ok=True)
            with pkl_out.open("wb") as fh:
                pickle.dump(
                    {"m_win": m_w, "m_pod": m_p, "m_pts": m_t, "m_stops": m_s},
                    fh,
                    protocol=pickle.HIGHEST_PROTOCOL,
                )
        elif pkl_out.exists():
            pkl_out.unlink()

        return {
            "gbdt_standalone": gbdt_metrics,
            "stack3_oof": {
                "weights_win": [round(v, 3) for v in ww],
                "weights_pod": [round(v, 3) for v in wp],
                "weights_pts": [round(v, 3) for v in wt],
                "weights_stops": [round(v, 3) for v in ws],
                "cv": t0_m,
                "h25": t1_m,
                "h26": t2_m,
            },
            "promoted_gbdt_into_stack": promote_gbdt,
        }

    mid_g = _eval_one_task(mid_npz, "mid", DEFAULT_MID_GBDT_PKL)
    pre_g = _eval_one_task(pre_npz, "pre", DEFAULT_PRE_GBDT_PKL)
    print(f"[FieldRankGBDT Mid-Race] {mid_g}", flush=True)
    print(f"[FieldRankGBDT Pre-Race] {pre_g}", flush=True)

    meta_cur = json.loads(meta_json.read_text(encoding="utf-8")) if meta_json.is_file() else {}
    if mid_g["promoted_gbdt_into_stack"]:
        meta_cur["midrace_stack3"] = mid_g["stack3_oof"]
    if pre_g["promoted_gbdt_into_stack"]:
        meta_cur["prerace_stack3"] = pre_g["stack3_oof"]
    meta_json.write_text(json.dumps(meta_cur, indent=2), encoding="utf-8")

    rep["midrace_gbdt"] = mid_g
    rep["prerace_gbdt"] = pre_g
    out_report.write_text(json.dumps(rep, indent=2), encoding="utf-8")
    return rep


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="v4 GPU Pairwise Set-Transformer & Pre-Race Research."
    )
    parser.add_argument("--export-all", action="store_true")
    parser.add_argument("--train-gpu", action="store_true")
    parser.add_argument("--train-gbdt", action="store_true")
    parser.add_argument("--data-dir", type=Path, default=DEFAULT_DATA_DIR)
    args = parser.parse_args(argv)
    if args.export_all:
        export_v4_datasets(data_dir=args.data_dir)
    if args.train_gpu:
        run_gpu_training_v4()
    if args.train_gbdt:
        run_gbdt_meta_benchmark()
    if not args.export_all and not args.train_gpu and not args.train_gbdt:
        parser.print_help()
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
