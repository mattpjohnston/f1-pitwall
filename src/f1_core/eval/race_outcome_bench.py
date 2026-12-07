"""End-to-end Pre-Race (Lap 0) and Mid-Race Live GP Outcome Benchmark Harness.

Strictly causal and zero-leakage:
- All priors, component ML models, and naive baseline calibrators are fitted ONLY on
  training races (`year <= 2024`).
- Evaluates proper scoring rules (Winner Top-1, Winner LogLoss, Winner Brier, Podium Brier,
  Points Brier, Spearman rho, Kendall tau, Expected Stops MAE, 10-bin ECE) across unseen
  2025 (24 races) and 2026 (22 races) holdouts.
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Literal, cast

import numpy as np
from pydantic import BaseModel, ConfigDict
from scipy.stats import kendalltau, spearmanr
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from f1_core.core.penalties import CausalPenaltyTracker
from f1_core.core.types import RaceData, RaceSpec
from f1_core.ingest.loader import build_event_stream, load_race
from f1_core.ingest.manifest import (
    discover_cached_races,
    discover_expanded_train_specs,
    resolve_race_dir,
)
from f1_core.ingest.practice import load_practice_priors
from f1_core.ingest.qualifying import (
    DEFAULT_QUALI_DIR,
    QualiDriver,
    QualiLap,
    QualiSessionData,
    QualiSessionMeta,
    QualiStint,
    QualiWeather,
    load_qualifying_session,
)
from f1_core.ingest.schemas import (
    load_drivers_json,
    load_weather_json,
)
from f1_core.metrics import brier_score, ece_score
from f1_core.models.live_registry import fit_expanded_v3_bundles
from f1_core.models.neural_research_v2 import DEFAULT_SET_WEIGHTS, SetTransformerV2Bundle
from f1_core.models.neural_research_v4 import (
    DEFAULT_META_JSON,
    DEFAULT_MID_GBDT_PKL,
    DEFAULT_MID_WEIGHTS,
    DEFAULT_PRE_GBDT_PKL,
    DEFAULT_PRE_WEIGHTS,
    PairwiseSetTransformerBundle,
    build_v4_midrace_snapshot,
    build_v4_prerace_snapshot,
    extract_quali_weekend_telemetry,
)
from f1_core.models.overtake import OvertakeModelBundle
from f1_core.models.pace_bayes import PriorParams
from f1_core.models.practice import (
    PracticeIntelligenceBundle,
    build_practice_bundle_from_dir,
)
from f1_core.models.prerace_priors import build_all_causal_form_snapshots
from f1_core.models.qualifying import (
    CutoffForecastReport,
    GpsTrackPoint,
    QualiDriverStanding,
    QualifyingIntelligenceBundle,
    ReleaseWindowReport,
    fit_track_evolution,
    forecast_quali_cutoffs,
)
from f1_core.models.sc_timing import (
    SCTimingModelBundle,
)
from f1_core.models.serialize import serialize_sim_models_json
from f1_core.sim.grid import (
    SimCalibrationParams,
    SimCarInitialState,
    SimInitialGrid,
    _load_causal_quali_gaps,
    apply_binary_temp,
    apply_win_calibration,
    build_sim_grid_at_lap,
    compute_causal_pit_corrected_win_prior,
)
from f1_core.sim.prerace import simulate_prerace_full_gp
from f1_core.sim.rust_accel import forecast_live_field_rust

DEFAULT_DATA_DIR = Path(__file__).resolve().parents[3] / "data"
DEFAULT_OUT_PATH = (
    Path(__file__).resolve().parents[3] / "outputs" / "eval_race_outcome_baseline.json"
)
DEFAULT_CHECKPOINTS: tuple[float, ...] = (0.20, 0.40, 0.50, 0.60, 0.75)

SplitFilter = Literal["holdout_2025", "reg_shift_2026"]


def _race_dir(spec: RaceSpec, data_dir: Path) -> Path:
    return resolve_race_dir(spec, data_dir)


def extract_actual_finish_order(
    race: RaceData,
    data_dir: Path | None = None,
) -> dict[int, int]:
    """Return official or lap-and-penalty-exact finishing rank (1..N) by driver_number."""
    if data_dir is not None:
        rdir = _race_dir(race.spec, data_dir)
        results_path = rdir / "results.json"
        if results_path.is_file() and results_path.stat().st_size > 2:
            raw = json.loads(results_path.read_text(encoding="utf-8"))
            if isinstance(raw, list) and len(raw) >= 10:
                parsed: list[tuple[int, int]] = []
                for row in raw:
                    if not isinstance(row, dict):
                        continue
                    dn = row.get("driver_number")
                    pos = row.get("position")
                    if isinstance(dn, int) and isinstance(pos, int) and pos >= 1:
                        parsed.append((pos, dn))
                if len(parsed) >= 10:
                    parsed.sort()
                    return {dn: rank for rank, (_, dn) in enumerate(parsed, start=1)}

    best_lap: dict[int, tuple[int, float]] = {}
    for lp in race.laps:
        prev = best_lap.get(lp.driver_number)
        if prev is None or lp.lap_number > prev[0]:
            best_lap[lp.driver_number] = (lp.lap_number, lp.finish_ts)

    if not best_lap:
        return {}

    pen_extra: dict[int, float] = {}
    if data_dir is not None:
        tracker = CausalPenaltyTracker()
        for ev in build_event_stream(race, data_dir):
            tracker.observe(ev)
        for dn in best_lap:
            extra = tracker.unserved_seconds(dn) + (
                20.0 if tracker.has_unserved_drive_through(dn) else 0.0
            )
            pen_extra[dn] = extra

    ranked = sorted(
        best_lap.items(),
        key=lambda item: (-item[1][0], item[1][1] + pen_extra.get(item[0], 0.0), item[0]),
    )
    return {dn: rank for rank, (dn, _) in enumerate(ranked, start=1)}


def extract_actual_remaining_stops(
    race: RaceData,
    decision_lap: int,
) -> dict[int, int]:
    """Count actual pit stops occurring strictly after `decision_lap` per driver."""
    drivers = {lp.driver_number for lp in race.laps}
    counts: dict[int, int] = dict.fromkeys(drivers, 0)
    if race.pits:
        for pit in race.pits:
            if pit.lap_number > decision_lap and pit.driver_number in counts:
                counts[pit.driver_number] += 1
        return counts

    by_drv: dict[int, list[tuple[int, int]]] = {}
    for lp in race.laps:
        by_drv.setdefault(lp.driver_number, []).append((lp.lap_number, lp.stint_number))
    for dn, seq in by_drv.items():
        seq.sort()
        last_stint: int | None = None
        for ln, st_num in seq:
            # Stint increments on the out-lap (pit_lap + 1), so pit_lap == ln - 1.
            if last_stint is not None and (ln - 1) > decision_lap and st_num > last_stint:
                counts[dn] += 1
            last_stint = st_num
    return counts


@dataclass(frozen=True)
class _CarPrediction:
    driver_number: int
    driver_code: str
    prob_win: float
    prob_podium: float
    prob_points: float
    expected_finish_pos: float
    expected_stops_remaining: float
    actual_finish_pos: int
    actual_stops_remaining: int


@dataclass(frozen=True)
class _RaceCheckpointPrediction:
    race_label: str
    year: int
    circuit: str
    split: str
    checkpoint_label: str
    decision_lap: int
    total_laps: int
    actual_winner_dn: int
    actual_winner_code: str
    cars: list[_CarPrediction]


class CheckpointSummaryMetrics(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    model_name: str
    split: str
    checkpoint: str
    n_races: int
    n_car_evals: int
    winner_top1_acc: float
    winner_logloss: float
    winner_brier_race: float
    winner_brier_binary: float
    podium_brier: float
    points_brier: float
    spearman_rho: float
    kendall_tau: float
    expected_stops_mae: float
    ece_win: float
    ece_podium: float
    ece_points: float


class PairedBootstrapComparison(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    split: str
    checkpoint: str
    comparison: str
    n_races: int
    winner_logloss_diff: float
    winner_logloss_ci95_lo: float
    winner_logloss_ci95_hi: float
    podium_brier_diff: float
    podium_brier_ci95_lo: float
    podium_brier_ci95_hi: float
    kendall_tau_diff: float
    kendall_tau_ci95_lo: float
    kendall_tau_ci95_hi: float


class FailureDiagnosticCase(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    race_label: str
    year: int
    circuit: str
    checkpoint: str
    decision_lap: int
    total_laps: int
    sim_winner_logloss: float
    pit_corr_winner_logloss: float
    logloss_excess_vs_pit_corr: float
    actual_winner_code: str
    actual_winner_sim_prob: float
    actual_winner_pos_at_lap: int
    actual_winner_alpha_mean: float
    actual_winner_beta_mean: float
    actual_winner_sim_stops_rem: float
    actual_winner_true_stops_rem: int
    sim_predicted_winner_code: str
    sim_predicted_winner_prob: float
    leader_at_lap_code: str


def _normalize_race_win_probs(raw_probs: Sequence[float]) -> np.ndarray:
    arr = np.clip(np.asarray(raw_probs, dtype=np.float64), 0.0, 1.0)
    total = float(np.sum(arr))
    if total <= 1e-12:
        return np.full(len(arr), 1.0 / max(len(arr), 1), dtype=np.float64)
    return arr / total


def _score_predictions(
    model_name: str,
    split: str,
    checkpoint: str,
    races_preds: Sequence[_RaceCheckpointPrediction],
) -> tuple[CheckpointSummaryMetrics, dict[str, dict[str, float]]]:
    n_races = len(races_preds)
    if n_races == 0:
        empty = CheckpointSummaryMetrics(
            model_name=model_name,
            split=split,
            checkpoint=checkpoint,
            n_races=0,
            n_car_evals=0,
            winner_top1_acc=0.0,
            winner_logloss=0.0,
            winner_brier_race=0.0,
            winner_brier_binary=0.0,
            podium_brier=0.0,
            points_brier=0.0,
            spearman_rho=0.0,
            kendall_tau=0.0,
            expected_stops_mae=0.0,
            ece_win=0.0,
            ece_podium=0.0,
            ece_points=0.0,
        )
        return empty, {}

    top1_hits: list[float] = []
    win_lls: list[float] = []
    win_briers_race: list[float] = []
    spearmans: list[float] = []
    kendalls: list[float] = []

    all_y_win: list[float] = []
    all_p_win: list[float] = []
    all_y_pod: list[float] = []
    all_p_pod: list[float] = []
    all_y_pts: list[float] = []
    all_p_pts: list[float] = []
    stop_errs: list[float] = []
    per_race_scores: dict[str, dict[str, float]] = {}

    for rp in races_preds:
        p_win_norm = _normalize_race_win_probs([c.prob_win for c in rp.cars])
        y_win = np.array([1.0 if c.actual_finish_pos == 1 else 0.0 for c in rp.cars], dtype=float)
        if np.sum(y_win) != 1.0:
            # Fallback if eventual winner wasn't among active cars (should rarely/never happen)
            winner_p = 1e-6
            top1_hit = 0.0
            win_br = float(np.sum((p_win_norm - y_win) ** 2))
        else:
            win_idx = int(np.argmax(y_win))
            winner_p = float(np.clip(p_win_norm[win_idx], 1e-6, 1.0))
            pred_win_idx = int(np.argmax(p_win_norm))
            top1_hit = 1.0 if pred_win_idx == win_idx else 0.0
            win_br = float(np.sum((p_win_norm - y_win) ** 2))

        win_ll = float(-math.log(winner_p))
        top1_hits.append(top1_hit)
        win_lls.append(win_ll)
        win_briers_race.append(win_br)

        pred_ranks = np.array([c.expected_finish_pos for c in rp.cars], dtype=float)
        true_ranks = np.array([float(c.actual_finish_pos) for c in rp.cars], dtype=float)
        if len(rp.cars) >= 3 and np.std(pred_ranks) > 1e-9 and np.std(true_ranks) > 1e-9:
            sp_val = float(cast(float, spearmanr(pred_ranks, true_ranks).statistic))
            kt_val = float(cast(float, kendalltau(pred_ranks, true_ranks).statistic))
            if not math.isfinite(sp_val):
                sp_val = 0.0
            if not math.isfinite(kt_val):
                kt_val = 0.0
        else:
            sp_val = 0.0
            kt_val = 0.0
        spearmans.append(sp_val)
        kendalls.append(kt_val)

        race_pod_briers: list[float] = []
        for idx, c in enumerate(rp.cars):
            pw = float(p_win_norm[idx])
            yw = 1.0 if c.actual_finish_pos == 1 else 0.0
            pp = float(np.clip(c.prob_podium, 0.0, 1.0))
            yp = 1.0 if c.actual_finish_pos <= 3 else 0.0
            pk = float(np.clip(c.prob_points, 0.0, 1.0))
            yk = 1.0 if c.actual_finish_pos <= 10 else 0.0
            all_p_win.append(pw)
            all_y_win.append(yw)
            all_p_pod.append(pp)
            all_y_pod.append(yp)
            all_p_pts.append(pk)
            all_y_pts.append(yk)
            race_pod_briers.append((pp - yp) ** 2)
            stop_errs.append(abs(c.expected_stops_remaining - float(c.actual_stops_remaining)))

        per_race_scores[rp.race_label] = {
            "winner_logloss": win_ll,
            "podium_brier": float(np.mean(race_pod_briers)) if race_pod_briers else 0.0,
            "kendall_tau": kt_val,
        }

    yw_arr = np.asarray(all_y_win, dtype=float)
    pw_arr = np.asarray(all_p_win, dtype=float)
    yp_arr = np.asarray(all_y_pod, dtype=float)
    pp_arr = np.asarray(all_p_pod, dtype=float)
    yk_arr = np.asarray(all_y_pts, dtype=float)
    pk_arr = np.asarray(all_p_pts, dtype=float)

    summary = CheckpointSummaryMetrics(
        model_name=model_name,
        split=split,
        checkpoint=checkpoint,
        n_races=n_races,
        n_car_evals=len(all_y_win),
        winner_top1_acc=round(float(np.mean(top1_hits)), 4),
        winner_logloss=round(float(np.mean(win_lls)), 4),
        winner_brier_race=round(float(np.mean(win_briers_race)), 4),
        winner_brier_binary=round(brier_score(yw_arr, pw_arr), 5),
        podium_brier=round(brier_score(yp_arr, pp_arr), 5),
        points_brier=round(brier_score(yk_arr, pk_arr), 5),
        spearman_rho=round(float(np.mean(spearmans)), 4),
        kendall_tau=round(float(np.mean(kendalls)), 4),
        expected_stops_mae=round(float(np.mean(stop_errs)) if stop_errs else 0.0, 4),
        ece_win=round(ece_score(yw_arr, pw_arr, n_bins=10), 5),
        ece_podium=round(ece_score(yp_arr, pp_arr, n_bins=10), 5),
        ece_points=round(ece_score(yk_arr, pk_arr, n_bins=10), 5),
    )
    return summary, per_race_scores


def _paired_race_bootstrap(
    split: str,
    checkpoint: str,
    comparison: str,
    scores_a: dict[str, dict[str, float]],
    scores_b: dict[str, dict[str, float]],
    n_boot: int = 1000,
    seed: int = 19,
) -> PairedBootstrapComparison:
    keys = sorted(set(scores_a) & set(scores_b))
    m = len(keys)
    if m == 0:
        return PairedBootstrapComparison(
            split=split,
            checkpoint=checkpoint,
            comparison=comparison,
            n_races=0,
            winner_logloss_diff=0.0,
            winner_logloss_ci95_lo=0.0,
            winner_logloss_ci95_hi=0.0,
            podium_brier_diff=0.0,
            podium_brier_ci95_lo=0.0,
            podium_brier_ci95_hi=0.0,
            kendall_tau_diff=0.0,
            kendall_tau_ci95_lo=0.0,
            kendall_tau_ci95_hi=0.0,
        )
    ll_d = np.array([scores_a[k]["winner_logloss"] - scores_b[k]["winner_logloss"] for k in keys])
    pb_d = np.array([scores_a[k]["podium_brier"] - scores_b[k]["podium_brier"] for k in keys])
    kt_d = np.array([scores_a[k]["kendall_tau"] - scores_b[k]["kendall_tau"] for k in keys])

    rng = np.random.default_rng(seed)
    ll_b = np.empty(n_boot, dtype=float)
    pb_b = np.empty(n_boot, dtype=float)
    kt_b = np.empty(n_boot, dtype=float)
    for b in range(n_boot):
        ix = rng.integers(0, m, size=m)
        ll_b[b] = float(np.mean(ll_d[ix]))
        pb_b[b] = float(np.mean(pb_d[ix]))
        kt_b[b] = float(np.mean(kt_d[ix]))

    return PairedBootstrapComparison(
        split=split,
        checkpoint=checkpoint,
        comparison=comparison,
        n_races=m,
        winner_logloss_diff=round(float(np.mean(ll_d)), 4),
        winner_logloss_ci95_lo=round(float(np.percentile(ll_b, 2.5)), 4),
        winner_logloss_ci95_hi=round(float(np.percentile(ll_b, 97.5)), 4),
        podium_brier_diff=round(float(np.mean(pb_d)), 5),
        podium_brier_ci95_lo=round(float(np.percentile(pb_b, 2.5)), 5),
        podium_brier_ci95_hi=round(float(np.percentile(pb_b, 97.5)), 5),
        kendall_tau_diff=round(float(np.mean(kt_d)), 4),
        kendall_tau_ci95_lo=round(float(np.percentile(kt_b, 2.5)), 4),
        kendall_tau_ci95_hi=round(float(np.percentile(kt_b, 97.5)), 4),
    )


def _fit_binary_logistic(x_tr: np.ndarray, y_tr: np.ndarray) -> Pipeline:
    pipe = Pipeline(
        [
            ("scaler", StandardScaler()),
            ("clf", LogisticRegression(C=1.0, max_iter=500)),
        ]
    )
    pipe.fit(x_tr, y_tr)
    return pipe


@dataclass(frozen=True)
class _NaiveMidRaceCalibrators:
    leader_win: Pipeline
    leader_pod: Pipeline
    leader_pts: Pipeline
    leader_stops_bins: list[tuple[float, float]]
    pit_corr_win: Pipeline
    pit_corr_pod: Pipeline
    pit_corr_pts: Pipeline


def _leader_features(grid: SimInitialGrid) -> tuple[np.ndarray, np.ndarray]:
    lap_frac = float(np.clip(grid.decision_lap / max(grid.total_laps, 1), 0.0, 1.0))
    rows: list[list[float]] = []
    positions = np.arange(1, len(grid.cars) + 1, dtype=float)
    min_t = min(c.cum_time_s for c in grid.cars)
    for pos, car in enumerate(grid.cars, start=1):
        gap = max(0.0, car.cum_time_s - min_t)
        rows.append([float(pos), gap, lap_frac, 1.0 if pos == 1 else 0.0])
    return np.asarray(rows, dtype=float), positions


def _pit_corrected_features(
    grid: SimInitialGrid,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    lap_frac = float(np.clip(grid.decision_lap / max(grid.total_laps, 1), 0.0, 1.0))
    virt_times: list[tuple[float, float, int, int]] = []
    needs_map: dict[int, bool] = {}
    for idx, car in enumerate(grid.cars):
        used_dry_cnt = int(car.used_soft) + int(car.used_medium) + int(car.used_hard)
        needs_stop = used_dry_cnt < 2 and (not car.used_wet_ever) and (grid.rainfall == 0)
        needs_map[idx] = needs_stop
        vt = car.cum_time_s + (grid.pit_lane_loss_s if needs_stop else 0.0)
        virt_times.append((vt, car.cum_time_s, car.driver_number, idx))

    virt_times.sort()
    min_vt = virt_times[0][0]
    virt_pos_by_idx: dict[int, int] = {}
    virt_gap_by_idx: dict[int, float] = {}
    for v_pos, (vt, _, _, idx) in enumerate(virt_times, start=1):
        virt_pos_by_idx[idx] = v_pos
        virt_gap_by_idx[idx] = max(0.0, vt - min_vt)

    rows: list[list[float]] = []
    v_positions = np.empty(len(grid.cars), dtype=float)
    v_needs = np.empty(len(grid.cars), dtype=float)
    for idx in range(len(grid.cars)):
        vp = float(virt_pos_by_idx[idx])
        vg = virt_gap_by_idx[idx]
        ns = 1.0 if needs_map[idx] else 0.0
        v_positions[idx] = vp
        v_needs[idx] = ns
        rows.append([vp, vg, lap_frac, ns])
    return np.asarray(rows, dtype=float), v_positions, v_needs


def _fit_midrace_naive_calibrators(
    train_races: Sequence[RaceData],
    priors: PriorParams,
    data_dir: Path,
    checkpoints: Sequence[float],
    circuit_overtake_rates: dict[str, float],
    global_overtake_rate: float,
    circuit_sc_rates: dict[str, float],
    global_sc_rate: float,
) -> _NaiveMidRaceCalibrators:
    x_lead: list[np.ndarray] = []
    x_pitc: list[np.ndarray] = []
    y_win: list[int] = []
    y_pod: list[int] = []
    y_pts: list[int] = []
    stops_pairs: list[tuple[float, int]] = []

    for race in train_races:
        actual_order = extract_actual_finish_order(race, data_dir)
        if len(actual_order) < 6:
            continue
        ov_rate = circuit_overtake_rates.get(race.circuit, global_overtake_rate)
        sc_rate = circuit_sc_rates.get(race.circuit, global_sc_rate)
        for frac in checkpoints:
            dec_lap = max(2, round(race.total_laps * frac))
            if dec_lap >= race.total_laps - 1:
                continue
            try:
                grid = build_sim_grid_at_lap(
                    race,
                    priors,
                    decision_lap=dec_lap,
                    data_dir=data_dir,
                    circuit_overtake_rate=ov_rate,
                    circuit_sc_rate=sc_rate,
                )
            except ValueError:
                continue
            if len(grid.cars) < 4:
                continue
            rem_stops = extract_actual_remaining_stops(race, dec_lap)
            xl, _ = _leader_features(grid)
            xp, _, _ = _pit_corrected_features(grid)
            x_lead.append(xl)
            x_pitc.append(xp)
            lap_frac = float(np.clip(dec_lap / max(race.total_laps, 1), 0.0, 1.0))
            for car in grid.cars:
                fin = actual_order.get(car.driver_number, len(actual_order) + 1)
                y_win.append(1 if fin == 1 else 0)
                y_pod.append(1 if fin <= 3 else 0)
                y_pts.append(1 if fin <= 10 else 0)
                stops_pairs.append((lap_frac, rem_stops.get(car.driver_number, 0)))

    xl_all = np.vstack(x_lead)
    xp_all = np.vstack(x_pitc)
    yw_arr = np.asarray(y_win, dtype=int)
    yp_arr = np.asarray(y_pod, dtype=int)
    yk_arr = np.asarray(y_pts, dtype=int)

    stops_bins: list[tuple[float, float]] = []
    for frac in checkpoints:
        near = [st for lf, st in stops_pairs if abs(lf - frac) <= 0.08]
        stops_bins.append((frac, float(np.mean(near)) if near else 0.5))

    return _NaiveMidRaceCalibrators(
        leader_win=_fit_binary_logistic(xl_all, yw_arr),
        leader_pod=_fit_binary_logistic(xl_all, yp_arr),
        leader_pts=_fit_binary_logistic(xl_all, yk_arr),
        leader_stops_bins=stops_bins,
        pit_corr_win=_fit_binary_logistic(xp_all, yw_arr),
        pit_corr_pod=_fit_binary_logistic(xp_all, yp_arr),
        pit_corr_pts=_fit_binary_logistic(xp_all, yk_arr),
    )


def _lookup_median_stops(bins: list[tuple[float, float]], lap_frac: float) -> float:
    best_frac, best_val = min(bins, key=lambda pair: abs(pair[0] - lap_frac))
    _ = best_frac
    return best_val


def _apply_starting_grid_order(
    cutoffs: CutoffForecastReport,
    q_drivers: Sequence[QualiDriver],
    rdir: Path,
) -> CutoffForecastReport:
    sg_p = rdir / "starting_grid.json"
    if len(cutoffs.standings) < 10 or not sg_p.is_file() or sg_p.stat().st_size <= 2:
        return cutoffs
    sg_rows = json.loads(sg_p.read_text(encoding="utf-8"))
    if not isinstance(sg_rows, list) or len(sg_rows) < 10:
        return cutoffs
    by_dn = {s.driver_number: s for s in cutoffs.standings}
    drv_map = {d.driver_number: d for d in q_drivers}
    sg_sorted = sorted(
        (row for row in sg_rows if isinstance(row, dict) and "driver_number" in row),
        key=lambda row: int(row.get("position") or 99),
    )
    reordered: list[QualiDriverStanding] = []
    for idx, row in enumerate(sg_sorted[:20], start=1):
        dn = int(row["driver_number"])
        if dn in by_dn:
            reordered.append(by_dn[dn].model_copy(update={"position": idx}))
        else:
            drv = drv_map.get(dn)
            lap_d = row.get("lap_duration")
            lap_f = float(lap_d) if isinstance(lap_d, (int, float)) else cutoffs.pole_lap_s + 3.5
            reordered.append(
                QualiDriverStanding(
                    position=idx,
                    driver_number=dn,
                    driver_code=drv.name_acronym if drv else f"D{dn}",
                    team_name=drv.team_name if drv else "Unknown",
                    best_lap_s=round(lap_f, 3),
                    gap_to_pole_s=round(max(0.0, lap_f - cutoffs.pole_lap_s), 3),
                    q1_best_s=None,
                    q2_best_s=None,
                    q3_best_s=None,
                    soft_sets_used=1,
                    prob_advance_q2=0.1,
                    prob_advance_q3=0.05,
                    prob_pole=0.0,
                    tyre_advice="SINGLE_SCRUB_THEN_NEW_SOFT",
                )
            )
    return cutoffs.model_copy(update={"standings": reordered}) if len(reordered) >= 10 else cutoffs


def load_practice_and_quali_for_race(
    race: RaceData,
    data_dir: Path,
) -> tuple[PracticeIntelligenceBundle, QualifyingIntelligenceBundle | None, str]:
    """Load causal FP2/FP1 practice and Qualifying standings for any cached race directory."""
    rdir = _race_dir(race.spec, data_dir)
    slug = f"{race.spec.year}_{race.circuit.lower().replace(' ', '_')}"
    practice = build_practice_bundle_from_dir(
        rdir,
        slug=slug,
        year=race.spec.year,
        circuit=race.circuit,
        session_key=race.spec.session_key,
    )

    # 1. Per-race cached qualifying JSONs (`quali_laps.json` + drivers/stints)
    quali_laps_p = rdir / "quali_laps.json"
    if quali_laps_p.is_file() and quali_laps_p.stat().st_size > 2:
        drivers_raw = load_drivers_json(
            (rdir / "quali_drivers.json")
            if (rdir / "quali_drivers.json").is_file()
            and (rdir / "quali_drivers.json").stat().st_size > 2
            else (rdir / "drivers.json")
        )
        laps_raw = json.loads(quali_laps_p.read_text(encoding="utf-8"))
        stints_p = rdir / "quali_stints.json"
        stints_raw = (
            json.loads(stints_p.read_text(encoding="utf-8"))
            if stints_p.is_file() and stints_p.stat().st_size > 2
            else []
        )
        weather_p = rdir / "quali_weather.json"
        weather_raw = (
            json.loads(weather_p.read_text(encoding="utf-8"))
            if weather_p.is_file() and weather_p.stat().st_size > 2
            else []
        )
        qmeta_p = rdir / "quali_meta.json"
        if qmeta_p.is_file() and qmeta_p.stat().st_size > 2:
            qmeta_j = json.loads(qmeta_p.read_text(encoding="utf-8"))
            qmeta = QualiSessionMeta(
                slug=slug,
                session_key=int(qmeta_j.get("session_key", race.spec.session_key)),
                year=race.spec.year,
                circuit=race.circuit,
                date_start=str(qmeta_j.get("date_start") or f"{race.spec.date}T12:00:00+00:00"),
                date_end=str(qmeta_j.get("date_end") or f"{race.spec.date}T13:00:00+00:00"),
            )
        else:
            valid_dates = [
                str(r["date_start"])
                for r in laps_raw
                if isinstance(r, dict) and r.get("date_start")
            ]
            d_start = min(valid_dates) if valid_dates else f"{race.spec.date}T12:00:00+00:00"
            d_end = max(valid_dates) if valid_dates else f"{race.spec.date}T13:00:00+00:00"
            qmeta = QualiSessionMeta(
                slug=slug,
                session_key=race.spec.session_key,
                year=race.spec.year,
                circuit=race.circuit,
                date_start=d_start,
                date_end=d_end,
            )

        q_drivers = [
            QualiDriver(
                driver_number=d.driver_number,
                name_acronym=d.name_acronym or f"D{d.driver_number}",
                team_name=d.team_name or "Unknown",
            )
            for d in drivers_raw
        ]
        q_laps = [QualiLap.model_validate(row) for row in laps_raw if isinstance(row, dict)]
        q_stints = [QualiStint.model_validate(row) for row in stints_raw if isinstance(row, dict)]
        q_weather = [
            QualiWeather.model_validate(row)
            for row in weather_raw
            if isinstance(row, dict) and row.get("date")
        ]
        q_session = QualiSessionData(
            meta=qmeta,
            drivers=q_drivers,
            laps=q_laps,
            stints=q_stints,
            weather=q_weather,
            top_telemetry=[],
        )
        evo = fit_track_evolution(q_session)
        cutoffs = _apply_starting_grid_order(
            forecast_quali_cutoffs(q_session, evo), q_drivers, rdir
        )
        if len(cutoffs.standings) >= 10:
            dummy_release = ReleaseWindowReport(
                reference_lap_s=cutoffs.pole_lap_s,
                optimal_release_offset_s=0,
                optimal_clean_air_score=100.0,
                optimal_net_delta_s=0.0,
                slots=[],
                rival_bubbles=[],
            )
            quali_bundle = QualifyingIntelligenceBundle(
                slug=slug,
                session_key=qmeta.session_key,
                year=race.spec.year,
                circuit=race.circuit,
                gps_spline=[
                    GpsTrackPoint(s_norm=0.0, x=0.0, y=0.0, z=0.0, elevation_m=0.0, curvature=0.0)
                ],
                track_evolution=evo,
                release_window=dummy_release,
                cutoffs=cutoffs,
                telemetry_comparison=None,
            )
            return practice, quali_bundle, "quali_cache"

    # 2. Featured qualifying telemetry directory (`data/qualifying/<slug>`)
    feat_q_dir = DEFAULT_QUALI_DIR if data_dir == DEFAULT_DATA_DIR else (data_dir / "qualifying")
    if (feat_q_dir / slug / "meta.json").is_file():
        q_session = load_qualifying_session(slug, feat_q_dir)
        evo = fit_track_evolution(q_session)
        cutoffs = _apply_starting_grid_order(
            forecast_quali_cutoffs(q_session, evo), q_session.drivers, rdir
        )
        if len(cutoffs.standings) >= 10:
            dummy_release = ReleaseWindowReport(
                reference_lap_s=cutoffs.pole_lap_s,
                optimal_release_offset_s=0,
                optimal_clean_air_score=100.0,
                optimal_net_delta_s=0.0,
                slots=[],
                rival_bubbles=[],
            )
            quali_bundle = QualifyingIntelligenceBundle(
                slug=slug,
                session_key=q_session.meta.session_key,
                year=race.spec.year,
                circuit=race.circuit,
                gps_spline=[],
                track_evolution=evo,
                release_window=dummy_release,
                cutoffs=cutoffs,
                telemetry_comparison=None,
            )
            return practice, quali_bundle, "quali_featured"

    return practice, None, "fp2_fallback"


def _build_zero_leakage_circuit_priors(
    race: RaceData,
    priors: PriorParams,
    data_dir: Path,
    ov_bundle: OvertakeModelBundle,
    sc_timing: SCTimingModelBundle,
) -> tuple[SimInitialGrid, int]:
    """Construct Lap-0 circuit priors using ONLY <=2024 trained models + pre-race FP2."""
    rdir = _race_dir(race.spec, data_dir)
    prac = load_practice_priors(race.spec, data_dir, priors)

    comp_offsets = {
        comp: float(
            (
                prac.compound_offset_vs_medium
                if prac is not None
                else priors.compound_pace_offset_vs_medium
            ).get(comp, 0.0)
        )
        for comp in ("SOFT", "MEDIUM", "HARD")
    }
    slope_mean = {
        comp: float(
            prac.long_run_slope.get(comp, priors.slope_prior(race.circuit, comp)[0])
            if prac is not None
            else priors.slope_prior(race.circuit, comp)[0]
        )
        for comp in ("SOFT", "MEDIUM", "HARD")
    }
    slope_std = {
        comp: float(math.sqrt(max(priors.slope_prior(race.circuit, comp)[1], 1e-6)))
        for comp in ("SOFT", "MEDIUM", "HARD")
    }

    # Pre-lights-out grid weather (earliest weather sample if present; zero Sunday lap times)
    track_temp = 30.0
    rainfall = 0
    weather_p = rdir / "weather.json"
    if weather_p.is_file() and weather_p.stat().st_size > 2:
        wrows = load_weather_json(weather_p)
        dated = [w for w in wrows if w.date is not None]
        if dated:
            first_w = min(dated, key=lambda w: w.date.timestamp() if w.date is not None else 0.0)
            track_temp = float(np.clip(first_w.track_temperature, -20.0, 90.0))
            rainfall = 1 if first_w.rainfall > 0 else 0

    pit_loss = float(
        priors.pit_lane_median_by_circuit.get(race.circuit, priors.pit_lane_global_median)
    )
    ov_rate = float(ov_bundle.circuit_pass_rates.get(race.circuit, ov_bundle.global_pass_rate))
    sc_rate = float(sc_timing.circuit_sc_rates.get(race.circuit, sc_timing.global_lap_rate))

    raw_drivers = load_drivers_json(rdir / "drivers.json")
    stub_cars: list[SimCarInitialState] = []
    for d in raw_drivers[:20]:
        stub_cars.append(
            SimCarInitialState(
                driver_number=d.driver_number,
                driver_code=d.name_acronym or str(d.driver_number),
                team_name=d.team_name or "Unknown",
                lap_number=1,
                cum_time_s=0.0,
                compound="MEDIUM",
                tyre_age=0,
                stint_number=1,
                stops_completed=0,
                used_soft=False,
                used_medium=True,
                used_hard=False,
                start_compound="MEDIUM",
                alpha_mean=90.0,
                alpha_std=0.5,
                beta_mean=0.06,
                beta_std=0.02,
                alpha_beta_cov=0.0,
                unserved_penalty_s=0.0,
                st_speed_kph=315.0,
            )
        )

    grid = SimInitialGrid(
        session_key=race.spec.session_key,
        year=race.spec.year,
        circuit=race.circuit,
        decision_lap=1,
        total_laps=max(race.total_laps, 2),
        track_temp=track_temp,
        rainfall=rainfall,
        circuit_overtake_rate=float(np.clip(ov_rate, 0.0, 1.0)),
        circuit_sc_rate=float(np.clip(sc_rate, 0.0, 1.0)),
        pit_lane_loss_s=float(np.clip(pit_loss, 10.0, 45.0)),
        out_lap_penalty_s=float(np.clip(priors.out_lap_penalty_s, -1.0, 12.0)),
        pit_stop_std_s=float(np.clip(priors.pit_stop_std, 0.1, 5.0)),
        out_lap_penalty_std_s=float(np.clip(priors.out_lap_penalty_std, 0.1, 5.0)),
        fuel_burn_s_per_lap=float(np.clip(priors.fuel_burn_s_per_lap, 0.0, 0.25)),
        obs_std_s=float(np.sqrt(max(priors.obs_var, 0.01))),
        sc_base_per_lap=float(np.clip(sc_rate, 0.0, 0.3)),
        wet_to_dry_pace_gain_s=float(np.clip(priors.wet_to_dry_pace_gain_s, -6.5, -1.5)),
        compound_offset_vs_medium=comp_offsets,
        pooled_compound_slope_mean=slope_mean,
        pooled_compound_slope_std=slope_std,
        cars=stub_cars,
    )
    return grid, rainfall


def _extract_quali_grid_features(
    practice: PracticeIntelligenceBundle,
    qualifying: QualifyingIntelligenceBundle | None,
) -> tuple[list[tuple[int, int, str, str, float]], str]:
    if qualifying is not None and len(qualifying.cutoffs.standings) >= 10:
        rows = [
            (r.position, r.driver_number, r.driver_code, r.team_name, r.gap_to_pole_s)
            for r in qualifying.cutoffs.standings[:20]
        ]
        return rows, "quali"
    rows = [
        (r.position, r.driver_number, r.driver_code, r.team_name, r.gap_to_best_s)
        for r in practice.standings[:20]
    ]
    return rows, "fp2"


@dataclass(frozen=True)
class _NaivePreRaceCalibrators:
    quali_win: Pipeline
    quali_pod: Pipeline
    quali_pts: Pipeline
    train_mean_stops: float


def _fit_prerace_naive_calibrators(
    train_races: Sequence[RaceData],
    data_dir: Path,
) -> _NaivePreRaceCalibrators:
    xs: list[list[float]] = []
    yw: list[int] = []
    yp: list[int] = []
    yk: list[int] = []
    all_stops: list[int] = []

    for race in train_races:
        actual_order = extract_actual_finish_order(race, data_dir)
        if len(actual_order) < 6:
            continue
        try:
            practice, quali, _ = load_practice_and_quali_for_race(race, data_dir)
        except (FileNotFoundError, ValueError):
            continue
        grid_rows, _ = _extract_quali_grid_features(practice, quali)
        if len(grid_rows) < 6:
            continue
        rem_stops = extract_actual_remaining_stops(race, 0)
        for gpos, dn, _, _, gap in grid_rows:
            fin = actual_order.get(dn, len(actual_order) + 1)
            xs.append([float(gpos), float(gap), 1.0 if gpos == 1 else 0.0])
            yw.append(1 if fin == 1 else 0)
            yp.append(1 if fin <= 3 else 0)
            yk.append(1 if fin <= 10 else 0)
            all_stops.append(rem_stops.get(dn, 1))

    x_arr = np.asarray(xs, dtype=float)
    return _NaivePreRaceCalibrators(
        quali_win=_fit_binary_logistic(x_arr, np.asarray(yw, dtype=int)),
        quali_pod=_fit_binary_logistic(x_arr, np.asarray(yp, dtype=int)),
        quali_pts=_fit_binary_logistic(x_arr, np.asarray(yk, dtype=int)),
        train_mean_stops=float(np.mean(all_stops)) if all_stops else 1.5,
    )


def run_race_outcome_benchmark(
    *,
    data_dir: Path = DEFAULT_DATA_DIR,
    n_rollouts: int = 400,
    checkpoints: Sequence[float] = DEFAULT_CHECKPOINTS,
    include_prerace: bool = True,
    use_causal_form: bool = False,
    use_set_transformer: bool = True,
    splits: Sequence[SplitFilter] = ("holdout_2025", "reg_shift_2026"),
    require_pits: bool = True,
    sim_cal: SimCalibrationParams | None = None,
) -> dict[str, object]:
    """Run full strictly causal Pre-Race + Mid-Race race-outcome evaluation."""
    specs = discover_cached_races(data_dir, require_pits=require_pits)
    all_races = [load_race(sp, data_dir) for sp in specs]
    train_races = [r for r in all_races if r.spec.split == "train_2024"]
    exp_specs = discover_expanded_train_specs(data_dir, min_year=2018, max_year=2024)
    exp_races = [load_race(sp, data_dir) for sp in exp_specs] if exp_specs else train_races
    if not exp_races:
        raise RuntimeError(f"No <=2024 training races found in {data_dir}")

    # Strictly fit ALL parameters, ML models, and naive baseline calibrators ONLY on <=2024!
    priors, sim_models = fit_expanded_v3_bundles(
        exp_races,
        data_dir,
        pass_cb_weight=0.5,
        sim_cal=sim_cal,
    )
    ov_b = sim_models.overtake
    sc_b = sim_models.sc_hazard
    sc_timing = sim_models.sc_timing
    dnf_b = sim_models.dnf_hazard
    if ov_b is None or sc_b is None or sc_timing is None:
        raise RuntimeError("Expanded v3 bundle missing overtake/sc components")
    models_json = serialize_sim_models_json(sim_models)
    form_snapshots = build_all_causal_form_snapshots(all_races) if use_causal_form else {}
    set_v4_mid = (
        PairwiseSetTransformerBundle.load(
            DEFAULT_MID_WEIGHTS,
            meta_path=DEFAULT_META_JSON,
            meta_key="midrace",
            gbdt_path=DEFAULT_MID_GBDT_PKL,
        )
        if use_set_transformer
        else None
    )
    set_v4_pre = (
        PairwiseSetTransformerBundle.load(
            DEFAULT_PRE_WEIGHTS,
            meta_path=DEFAULT_META_JSON,
            meta_key="prerace",
            gbdt_path=DEFAULT_PRE_GBDT_PKL,
        )
        if use_set_transformer
        else None
    )
    set_bundle = (
        SetTransformerV2Bundle.load(DEFAULT_SET_WEIGHTS)
        if (use_set_transformer and set_v4_mid is None)
        else None
    )

    mid_cal = _fit_midrace_naive_calibrators(
        train_races=train_races,
        priors=priors,
        data_dir=data_dir,
        checkpoints=checkpoints,
        circuit_overtake_rates=ov_b.circuit_pass_rates,
        global_overtake_rate=ov_b.global_pass_rate,
        circuit_sc_rates=sc_b.circuit_sc_rates,
        global_sc_rate=sc_b.global_sc_rate,
    )
    pre_cal = _fit_prerace_naive_calibrators(train_races, data_dir) if include_prerace else None

    sim_preds: dict[str, dict[str, list[_RaceCheckpointPrediction]]] = {}
    lead_preds: dict[str, dict[str, list[_RaceCheckpointPrediction]]] = {}
    pitc_preds: dict[str, dict[str, list[_RaceCheckpointPrediction]]] = {}
    prerace_sim_preds: dict[str, list[_RaceCheckpointPrediction]] = {}
    prerace_naive_preds: dict[str, list[_RaceCheckpointPrediction]] = {}
    prerace_sources: dict[str, dict[str, int]] = {}
    diagnostics: list[FailureDiagnosticCase] = []

    cp_labels = [f"{round(frac * 100)}%" for frac in checkpoints]
    for sp in (*splits, "combined_unseen"):
        sim_preds[sp] = {lbl: [] for lbl in cp_labels}
        lead_preds[sp] = {lbl: [] for lbl in cp_labels}
        pitc_preds[sp] = {lbl: [] for lbl in cp_labels}
        prerace_sim_preds[sp] = []
        prerace_naive_preds[sp] = []
        prerace_sources[sp] = {"quali_cache": 0, "quali_featured": 0, "fp2_fallback": 0}

    for sp in splits:
        eval_races = [r for r in all_races if r.spec.split == sp]
        for race in eval_races:
            race_label = f"{race.spec.year}_{race.spec.circuit}"
            actual_order = extract_actual_finish_order(race, data_dir)
            if len(actual_order) < 6:
                continue
            winner_dn = next((dn for dn, rk in actual_order.items() if rk == 1), -1)
            code_map = {lp.driver_number: lp.driver_code for lp in race.laps}
            winner_code = code_map.get(winner_dn, str(winner_dn))
            rdir = resolve_race_dir(race.spec, data_dir)
            q_telem = extract_quali_weekend_telemetry(rdir)

            # --- Pre-Race Lap 0 ---
            if include_prerace and pre_cal is not None:
                try:
                    practice, quali, q_src = load_practice_and_quali_for_race(race, data_dir)
                    prerace_sources[sp][q_src] = prerace_sources[sp].get(q_src, 0) + 1
                    prerace_sources["combined_unseen"][q_src] = (
                        prerace_sources["combined_unseen"].get(q_src, 0) + 1
                    )
                    circ_priors, start_rain = _build_zero_leakage_circuit_priors(
                        race, priors, data_dir, ov_b, sc_timing
                    )
                    pre_bundle = simulate_prerace_full_gp(
                        practice=practice,
                        qualifying=quali,
                        circuit_priors=circ_priors,
                        sc_timing=sc_timing,
                        rainfall=start_rain,
                        n_rollouts=n_rollouts,
                        seed=42,
                        dnf_hazard=dnf_b,
                        sim_cal=sim_cal,
                        circuit_prerace_priors=sim_models.prerace_priors,
                        form_snapshot=(
                            form_snapshots.get((race.spec.date[:10], race.spec.session_key))
                            if use_causal_form
                            else None
                        ),
                        models_json_override=models_json,
                        neural_hawkes=sim_models.neural_hawkes,
                        race_dir=rdir,
                        include_pole_strategies=False,
                    )
                    rem_stops_0 = extract_actual_remaining_stops(race, 0)
                    v4_pre_out: (
                        tuple[
                            list[int],
                            np.ndarray,
                            np.ndarray,
                            np.ndarray,
                            np.ndarray,
                            np.ndarray,
                            np.ndarray,
                            np.ndarray,
                        ]
                        | None
                    ) = None
                    if set_v4_pre is not None and use_set_transformer:
                        p_drvs, px_m, pe_m, ps_m, p_mk = build_v4_prerace_snapshot(
                            pre_bundle.prerace_grid,
                            pre_bundle,
                            practice=practice,
                            qualifying=quali,
                            race_dir=rdir,
                            sc_timing=sc_timing,
                            neural_hawkes=sim_models.neural_hawkes,
                            circuit_prerace_priors=sim_models.prerace_priors,
                        )
                        if p_drvs:
                            pw_p, pp_p, pt_p, ep_p, es_p = set_v4_pre.predict_snapshot(
                                px_m[None, ...], pe_m[None, ...], ps_m[None, ...], p_mk[None, ...]
                            )
                            v4_pre_out = (
                                p_drvs,
                                px_m[p_mk > 0.5],
                                pw_p[0],
                                pp_p[0],
                                pt_p[0],
                                ep_p[0],
                                es_p[0],
                                p_mk,
                            )

                    raw_pw0 = np.array(
                        [df.prob_win for df in pre_bundle.driver_forecasts], dtype=float
                    )
                    raw_pp0 = np.array(
                        [df.prob_podium for df in pre_bundle.driver_forecasts], dtype=float
                    )
                    raw_pk0 = np.array(
                        [df.prob_points for df in pre_bundle.driver_forecasts], dtype=float
                    )
                    raw_ep0 = np.array(
                        [df.expected_finish_pos for df in pre_bundle.driver_forecasts], dtype=float
                    )
                    raw_es0 = np.full(len(pre_bundle.driver_forecasts), 1.5, dtype=float)
                    if sim_cal is not None:
                        raw_pw0 = apply_win_calibration(
                            raw_pw0,
                            temp=sim_cal.prerace_win_temp,
                            smooth_eps=sim_cal.prerace_win_eps,
                        )
                        raw_pp0 = apply_binary_temp(raw_pp0, temp=sim_cal.prerace_pod_temp)
                        raw_pk0 = apply_binary_temp(raw_pk0, temp=sim_cal.prerace_pts_temp)
                        if (
                            sim_cal.prerace_hist_blend > 0.0
                            and sim_cal.hist_grid_win_prior is not None
                            and sim_cal.hist_grid_pod_prior is not None
                            and sim_cal.hist_grid_pts_prior is not None
                            and sim_cal.hist_grid_exp_pos is not None
                        ):
                            b_h = float(sim_cal.prerace_hist_blend)
                            g_idx = [
                                min(max(df.grid_position - 1, 0), 19)
                                for df in pre_bundle.driver_forecasts
                            ]
                            hw = np.array(
                                [sim_cal.hist_grid_win_prior[g] for g in g_idx], dtype=float
                            )
                            hw = hw / max(float(np.sum(hw)), 1e-8)
                            hp = np.array(
                                [sim_cal.hist_grid_pod_prior[g] for g in g_idx], dtype=float
                            )
                            hk = np.array(
                                [sim_cal.hist_grid_pts_prior[g] for g in g_idx], dtype=float
                            )
                            he = np.array(
                                [sim_cal.hist_grid_exp_pos[g] for g in g_idx], dtype=float
                            )
                            raw_pw0 = (1.0 - b_h) * raw_pw0 + b_h * hw
                            raw_pp0 = (1.0 - b_h) * raw_pp0 + b_h * hp
                            raw_pk0 = (1.0 - b_h) * raw_pk0 + b_h * hk
                            raw_ep0 = (1.0 - b_h) * raw_ep0 + b_h * he

                    if set_v4_pre is not None and v4_pre_out is not None:
                        p_drvs, px_act, pw_p, pp_p, pt_p, ep_p, es_p, _ = v4_pre_out
                        sim_ov0 = {
                            df.driver_number: (
                                float(raw_pw0[idx]),
                                float(raw_pp0[idx]),
                                float(raw_pk0[idx]),
                                float(raw_ep0[idx]),
                                float(raw_es0[idx]),
                            )
                            for idx, df in enumerate(pre_bundle.driver_forecasts)
                        }
                        blended0 = set_v4_pre.blend_with_sim(
                            drv_ids=p_drvs,
                            pw_model=pw_p,
                            pp_model=pp_p,
                            pt_model=pt_p,
                            ep_model=ep_p,
                            es_model=es_p,
                            fc=pre_bundle,
                            progress=0.0,
                            x_active=px_act,
                            sim_overrides=sim_ov0,
                        )
                        for idx, df in enumerate(pre_bundle.driver_forecasts):
                            if df.driver_number in blended0:
                                bw, bp, bt, be, bs = blended0[df.driver_number]
                                raw_pw0[idx] = bw
                                raw_pp0[idx] = bp
                                raw_pk0[idx] = bt
                                raw_ep0[idx] = be
                                raw_es0[idx] = bs
                        raw_pw0 = raw_pw0 / max(float(np.sum(raw_pw0)), 1e-12)

                    sim_cars_0: list[_CarPrediction] = []
                    for idx, df in enumerate(pre_bundle.driver_forecasts):
                        sim_cars_0.append(
                            _CarPrediction(
                                driver_number=df.driver_number,
                                driver_code=df.driver_code,
                                prob_win=float(raw_pw0[idx]),
                                prob_podium=float(raw_pp0[idx]),
                                prob_points=float(raw_pk0[idx]),
                                expected_finish_pos=float(raw_ep0[idx]),
                                expected_stops_remaining=float(raw_es0[idx]),
                                actual_finish_pos=actual_order.get(
                                    df.driver_number, len(actual_order) + 1
                                ),
                                actual_stops_remaining=rem_stops_0.get(df.driver_number, 1),
                            )
                        )
                    sim_rp0 = _RaceCheckpointPrediction(
                        race_label=race_label,
                        year=race.spec.year,
                        circuit=race.circuit,
                        split=sp,
                        checkpoint_label="lap0",
                        decision_lap=0,
                        total_laps=race.total_laps,
                        actual_winner_dn=winner_dn,
                        actual_winner_code=winner_code,
                        cars=sim_cars_0,
                    )
                    prerace_sim_preds[sp].append(sim_rp0)
                    prerace_sim_preds["combined_unseen"].append(sim_rp0)

                    grid_rows, _ = _extract_quali_grid_features(practice, quali)
                    x_q = np.array(
                        [
                            [float(gp), float(gap), 1.0 if gp == 1 else 0.0]
                            for gp, _, _, _, gap in grid_rows
                        ],
                        dtype=float,
                    )
                    q_pw = pre_cal.quali_win.predict_proba(x_q)[:, 1]
                    q_pp = pre_cal.quali_pod.predict_proba(x_q)[:, 1]
                    q_pk = pre_cal.quali_pts.predict_proba(x_q)[:, 1]
                    naive_cars_0 = [
                        _CarPrediction(
                            driver_number=dn,
                            driver_code=dcode,
                            prob_win=float(q_pw[idx]),
                            prob_podium=float(q_pp[idx]),
                            prob_points=float(q_pk[idx]),
                            expected_finish_pos=float(gp),
                            expected_stops_remaining=pre_cal.train_mean_stops,
                            actual_finish_pos=actual_order.get(dn, len(actual_order) + 1),
                            actual_stops_remaining=rem_stops_0.get(dn, 1),
                        )
                        for idx, (gp, dn, dcode, _, _) in enumerate(grid_rows)
                    ]
                    naive_rp0 = _RaceCheckpointPrediction(
                        race_label=race_label,
                        year=race.spec.year,
                        circuit=race.circuit,
                        split=sp,
                        checkpoint_label="lap0",
                        decision_lap=0,
                        total_laps=race.total_laps,
                        actual_winner_dn=winner_dn,
                        actual_winner_code=winner_code,
                        cars=naive_cars_0,
                    )
                    prerace_naive_preds[sp].append(naive_rp0)
                    prerace_naive_preds["combined_unseen"].append(naive_rp0)
                except (FileNotFoundError, ValueError) as exc:
                    print(f"  [warn] pre-race skipped {race_label}: {exc}", flush=True)

            # --- Mid-Race Live Checkpoints ---
            ov_rate = ov_b.circuit_pass_rates.get(race.circuit, ov_b.global_pass_rate)
            sc_rate = sc_b.circuit_sc_rates.get(race.circuit, sc_b.global_sc_rate)
            lap1_pos = {
                lp.driver_number: lp.race_position_finish for lp in race.laps if lp.lap_number == 1
            }
            q_gaps = _load_causal_quali_gaps(resolve_race_dir(race.spec, data_dir))
            for frac, cp_lbl in zip(checkpoints, cp_labels, strict=True):
                dec_lap = max(2, round(race.total_laps * frac))
                if dec_lap >= race.total_laps - 1:
                    continue
                try:
                    grid = build_sim_grid_at_lap(
                        race,
                        priors,
                        decision_lap=dec_lap,
                        data_dir=data_dir,
                        circuit_overtake_rate=ov_rate,
                        circuit_sc_rate=sc_rate,
                        dnf_hazard=dnf_b,
                        ml7_pace=sim_models.ml7_pace,
                        ml7_pace_blend=sim_cal.ml7_pace_blend if sim_cal is not None else 0.35,
                        sc_timing=sc_timing,
                        neural_hawkes=sim_models.neural_hawkes,
                    )
                except ValueError:
                    continue
                if len(grid.cars) < 4:
                    continue

                fc = forecast_live_field_rust(
                    grid,
                    models_json_override=models_json,
                    n_rollouts=n_rollouts,
                    seed=42,
                )
                fc_by_dn = {d.driver_number: d for d in fc.drivers}
                rem_stops = extract_actual_remaining_stops(race, dec_lap)
                lap_frac = float(np.clip(dec_lap / max(race.total_laps, 1), 0.0, 1.0))

                xl, lead_pos = _leader_features(grid)
                lead_pw = mid_cal.leader_win.predict_proba(xl)[:, 1]
                lead_pp = mid_cal.leader_pod.predict_proba(xl)[:, 1]
                lead_pk = mid_cal.leader_pts.predict_proba(xl)[:, 1]
                lead_stops = _lookup_median_stops(mid_cal.leader_stops_bins, lap_frac)

                xp, pitc_pos, pitc_needs = _pit_corrected_features(grid)
                pitc_pw = mid_cal.pit_corr_win.predict_proba(xp)[:, 1]
                pitc_pp = mid_cal.pit_corr_pod.predict_proba(xp)[:, 1]
                pitc_pk = mid_cal.pit_corr_pts.predict_proba(xp)[:, 1]

                sim_raw_pw = np.array(
                    [fc_by_dn[c.driver_number].prob_win for c in grid.cars], dtype=float
                )
                sim_raw_pp = np.array(
                    [fc_by_dn[c.driver_number].prob_podium for c in grid.cars], dtype=float
                )
                sim_raw_pk = np.array(
                    [fc_by_dn[c.driver_number].prob_points for c in grid.cars], dtype=float
                )
                sim_raw_ep = np.array(
                    [fc_by_dn[c.driver_number].expected_finish_pos for c in grid.cars],
                    dtype=float,
                )
                sim_raw_es = np.array(
                    [fc_by_dn[c.driver_number].expected_stops_remaining for c in grid.cars],
                    dtype=float,
                )
                v4_mid_out: (
                    tuple[
                        list[int],
                        np.ndarray,
                        np.ndarray,
                        np.ndarray,
                        np.ndarray,
                        np.ndarray,
                        np.ndarray,
                    ]
                    | None
                ) = None
                if set_v4_mid is not None and use_set_transformer:
                    sc_fc_mid = sc_timing.forecast(
                        circuit=race.circuit,
                        current_lap=dec_lap,
                        total_laps=race.total_laps,
                        rainfall=grid.rainfall,
                        prev_sc_count=grid.prev_sc_count,
                        laps_since_last_sc=grid.laps_since_sc,
                        neural_hawkes=sim_models.neural_hawkes,
                    )
                    m_drvs, mx_m, me_m, ms_m, m_mk = build_v4_midrace_snapshot(
                        grid,
                        fc,
                        grid_pos_by_drv=lap1_pos,
                        quali_gaps=q_gaps,
                        quali_telem=q_telem,
                        race_laps=race.laps,
                        sc_next5_prob=float(sc_fc_mid.prob_next_5_laps),
                        sc_rem_prob=float(sc_fc_mid.prob_any_remaining),
                    )
                    if m_drvs:
                        pw_m, pp_m, pt_m, ep_m, es_m = set_v4_mid.predict_snapshot(
                            mx_m[None, ...], me_m[None, ...], ms_m[None, ...], m_mk[None, ...]
                        )
                        v4_mid_out = (
                            m_drvs,
                            mx_m[m_mk > 0.5],
                            pw_m[0],
                            pp_m[0],
                            pt_m[0],
                            ep_m[0],
                            es_m[0],
                        )
                set_preds = (
                    set_bundle.predict_from_live(
                        grid, fc, grid_pos_by_drv=lap1_pos, quali_gaps=q_gaps
                    )
                    if (set_bundle is not None and set_v4_mid is None)
                    else None
                )
                if sim_cal is not None:
                    sim_raw_pw = apply_win_calibration(
                        sim_raw_pw, temp=sim_cal.win_prob_temp, smooth_eps=sim_cal.win_smooth_eps
                    )
                    if sim_cal.live_trackpos_blend > 0.0:
                        pw_pos = compute_causal_pit_corrected_win_prior(
                            grid, tau_base=sim_cal.live_trackpos_tau
                        )
                        w_pos = float(sim_cal.live_trackpos_blend) * (
                            float(grid.decision_lap) / float(max(grid.total_laps, 1))
                        )
                        sim_raw_pw = (1.0 - w_pos) * sim_raw_pw + w_pos * pw_pos
                        sim_raw_pw = sim_raw_pw / max(float(np.sum(sim_raw_pw)), 1e-12)
                    sim_raw_pp = apply_binary_temp(sim_raw_pp, temp=sim_cal.pod_prob_temp)
                    sim_raw_pk = apply_binary_temp(sim_raw_pk, temp=sim_cal.pts_prob_temp)
                if set_v4_mid is not None and v4_mid_out is not None and use_set_transformer:
                    m_drvs, mx_act, pw_m, pp_m, pt_m, ep_m, es_m = v4_mid_out
                    sim_ov_m = {
                        c.driver_number: (
                            float(sim_raw_pw[i]),
                            float(sim_raw_pp[i]),
                            float(sim_raw_pk[i]),
                            float(sim_raw_ep[i]),
                            float(sim_raw_es[i]),
                        )
                        for i, c in enumerate(grid.cars)
                    }
                    blended_m = set_v4_mid.blend_with_sim(
                        drv_ids=m_drvs,
                        pw_model=pw_m,
                        pp_model=pp_m,
                        pt_model=pt_m,
                        ep_model=ep_m,
                        es_model=es_m,
                        fc=fc,
                        progress=lap_frac,
                        x_active=mx_act,
                        sim_overrides=sim_ov_m,
                    )
                    for idx, c in enumerate(grid.cars):
                        if c.driver_number in blended_m:
                            bw, bp, bt, be, bs = blended_m[c.driver_number]
                            sim_raw_pw[idx] = bw
                            sim_raw_pp[idx] = bp
                            sim_raw_pk[idx] = bt
                            sim_raw_ep[idx] = be
                            sim_raw_es[idx] = bs
                    sim_raw_pw = sim_raw_pw / max(float(np.sum(sim_raw_pw)), 1e-12)
                elif set_preds is not None and use_set_transformer:
                    w_set = (
                        float(sim_cal.set_transformer_blend)
                        if (sim_cal is not None and sim_cal.set_transformer_blend > 0.0)
                        else 0.50
                    )
                    sp_pw = np.array(
                        [set_preds[c.driver_number][0] for c in grid.cars], dtype=float
                    )
                    sp_pp = np.array(
                        [set_preds[c.driver_number][1] for c in grid.cars], dtype=float
                    )
                    sp_pk = np.array(
                        [set_preds[c.driver_number][2] for c in grid.cars], dtype=float
                    )
                    sp_ep = np.array(
                        [set_preds[c.driver_number][3] for c in grid.cars], dtype=float
                    )
                    sim_raw_pw = (1.0 - w_set) * sim_raw_pw + w_set * sp_pw
                    sim_raw_pw = sim_raw_pw / max(float(np.sum(sim_raw_pw)), 1e-12)
                    sim_raw_pp = (1.0 - w_set) * sim_raw_pp + w_set * sp_pp
                    sim_raw_pk = (1.0 - w_set) * sim_raw_pk + w_set * sp_pk
                    sim_raw_ep = (1.0 - w_set) * sim_raw_ep + w_set * sp_ep

                sim_cars: list[_CarPrediction] = []
                lead_cars: list[_CarPrediction] = []
                pitc_cars: list[_CarPrediction] = []
                for idx, car in enumerate(grid.cars):
                    fin = actual_order.get(car.driver_number, len(actual_order) + 1)
                    true_st = rem_stops.get(car.driver_number, 0)
                    sim_cars.append(
                        _CarPrediction(
                            driver_number=car.driver_number,
                            driver_code=car.driver_code,
                            prob_win=float(sim_raw_pw[idx]),
                            prob_podium=float(sim_raw_pp[idx]),
                            prob_points=float(sim_raw_pk[idx]),
                            expected_finish_pos=float(sim_raw_ep[idx]),
                            expected_stops_remaining=float(sim_raw_es[idx]),
                            actual_finish_pos=fin,
                            actual_stops_remaining=true_st,
                        )
                    )
                    lead_cars.append(
                        _CarPrediction(
                            driver_number=car.driver_number,
                            driver_code=car.driver_code,
                            prob_win=float(lead_pw[idx]),
                            prob_podium=float(lead_pp[idx]),
                            prob_points=float(lead_pk[idx]),
                            expected_finish_pos=float(lead_pos[idx]),
                            expected_stops_remaining=lead_stops,
                            actual_finish_pos=fin,
                            actual_stops_remaining=true_st,
                        )
                    )
                    pitc_cars.append(
                        _CarPrediction(
                            driver_number=car.driver_number,
                            driver_code=car.driver_code,
                            prob_win=float(pitc_pw[idx]),
                            prob_podium=float(pitc_pp[idx]),
                            prob_points=float(pitc_pk[idx]),
                            expected_finish_pos=float(pitc_pos[idx]),
                            expected_stops_remaining=float(pitc_needs[idx]),
                            actual_finish_pos=fin,
                            actual_stops_remaining=true_st,
                        )
                    )

                sim_rp = _RaceCheckpointPrediction(
                    race_label=race_label,
                    year=race.spec.year,
                    circuit=race.circuit,
                    split=sp,
                    checkpoint_label=cp_lbl,
                    decision_lap=dec_lap,
                    total_laps=race.total_laps,
                    actual_winner_dn=winner_dn,
                    actual_winner_code=winner_code,
                    cars=sim_cars,
                )
                lead_rp = _RaceCheckpointPrediction(
                    race_label=race_label,
                    year=race.spec.year,
                    circuit=race.circuit,
                    split=sp,
                    checkpoint_label=cp_lbl,
                    decision_lap=dec_lap,
                    total_laps=race.total_laps,
                    actual_winner_dn=winner_dn,
                    actual_winner_code=winner_code,
                    cars=lead_cars,
                )
                pitc_rp = _RaceCheckpointPrediction(
                    race_label=race_label,
                    year=race.spec.year,
                    circuit=race.circuit,
                    split=sp,
                    checkpoint_label=cp_lbl,
                    decision_lap=dec_lap,
                    total_laps=race.total_laps,
                    actual_winner_dn=winner_dn,
                    actual_winner_code=winner_code,
                    cars=pitc_cars,
                )
                sim_preds[sp][cp_lbl].append(sim_rp)
                lead_preds[sp][cp_lbl].append(lead_rp)
                pitc_preds[sp][cp_lbl].append(pitc_rp)
                sim_preds["combined_unseen"][cp_lbl].append(sim_rp)
                lead_preds["combined_unseen"][cp_lbl].append(lead_rp)
                pitc_preds["combined_unseen"][cp_lbl].append(pitc_rp)

                # Diagnostic tracking for worst Sim20 vs PitCorrectedOrder checkpoints
                sim_p_norm = _normalize_race_win_probs([c.prob_win for c in sim_cars])
                pitc_p_norm = _normalize_race_win_probs([c.prob_win for c in pitc_cars])
                win_idx = next(
                    (i for i, c in enumerate(sim_cars) if c.actual_finish_pos == 1),
                    None,
                )
                if win_idx is not None:
                    sim_ll_r = float(-math.log(float(np.clip(sim_p_norm[win_idx], 1e-6, 1.0))))
                    pitc_ll_r = float(-math.log(float(np.clip(pitc_p_norm[win_idx], 1e-6, 1.0))))
                    pred_win_i = int(np.argmax(sim_p_norm))
                    w_car = grid.cars[win_idx]
                    w_live = fc_by_dn[w_car.driver_number]
                    diagnostics.append(
                        FailureDiagnosticCase(
                            race_label=race_label,
                            year=race.spec.year,
                            circuit=race.circuit,
                            checkpoint=cp_lbl,
                            decision_lap=dec_lap,
                            total_laps=race.total_laps,
                            sim_winner_logloss=round(sim_ll_r, 4),
                            pit_corr_winner_logloss=round(pitc_ll_r, 4),
                            logloss_excess_vs_pit_corr=round(sim_ll_r - pitc_ll_r, 4),
                            actual_winner_code=w_car.driver_code,
                            actual_winner_sim_prob=round(float(sim_p_norm[win_idx]), 4),
                            actual_winner_pos_at_lap=w_live.current_position,
                            actual_winner_alpha_mean=round(w_car.alpha_mean, 3),
                            actual_winner_beta_mean=round(w_car.beta_mean, 4),
                            actual_winner_sim_stops_rem=round(w_live.expected_stops_remaining, 2),
                            actual_winner_true_stops_rem=rem_stops.get(w_car.driver_number, 0),
                            sim_predicted_winner_code=sim_cars[pred_win_i].driver_code,
                            sim_predicted_winner_prob=round(float(sim_p_norm[pred_win_i]), 4),
                            leader_at_lap_code=fc.leader_code,
                        )
                    )

    summaries: list[CheckpointSummaryMetrics] = []
    bootstraps: list[PairedBootstrapComparison] = []

    for sp in (*splits, "combined_unseen"):
        if include_prerace and prerace_sim_preds[sp]:
            s_pre_sim, r_pre_sim = _score_predictions(
                "Sim20_PreRace", sp, "lap0", prerace_sim_preds[sp]
            )
            s_pre_naive, r_pre_naive = _score_predictions(
                "QualiGrid", sp, "lap0", prerace_naive_preds[sp]
            )
            summaries.extend([s_pre_sim, s_pre_naive])
            bootstraps.append(
                _paired_race_bootstrap(
                    sp, "lap0", "Sim20_PreRace - QualiGrid", r_pre_sim, r_pre_naive
                )
            )

        for cp_lbl in cp_labels:
            s_sim, r_sim = _score_predictions("Sim20_Live", sp, cp_lbl, sim_preds[sp][cp_lbl])
            s_lead, r_lead = _score_predictions("LeaderNow", sp, cp_lbl, lead_preds[sp][cp_lbl])
            s_pitc, r_pitc = _score_predictions(
                "PitCorrectedOrder", sp, cp_lbl, pitc_preds[sp][cp_lbl]
            )
            summaries.extend([s_sim, s_lead, s_pitc])
            bootstraps.append(
                _paired_race_bootstrap(sp, cp_lbl, "Sim20_Live - LeaderNow", r_sim, r_lead)
            )
            bootstraps.append(
                _paired_race_bootstrap(sp, cp_lbl, "Sim20_Live - PitCorrectedOrder", r_sim, r_pitc)
            )

    diagnostics.sort(key=lambda d: d.logloss_excess_vs_pit_corr, reverse=True)
    return {
        "schema_version": "1.0.0",
        "n_train_races": len(exp_races),
        "n_rollouts": n_rollouts,
        "checkpoints": ["lap0", *cp_labels] if include_prerace else cp_labels,
        "prerace_sources": prerace_sources,
        "metrics": [m.model_dump() for m in summaries],
        "paired_bootstrap": [b.model_dump() for b in bootstraps],
        "top_failure_diagnostics": [d.model_dump() for d in diagnostics[:10]],
    }


def _print_summary_table(report: dict[str, object]) -> None:
    metrics = cast(list[dict[str, object]], report["metrics"])
    print(f"\n=== RACE OUTCOME BENCHMARK (n_train={report['n_train_races']}) ===", flush=True)
    for sp in ("holdout_2025", "reg_shift_2026", "combined_unseen"):
        rows = [m for m in metrics if m["split"] == sp]
        if not rows:
            continue
        print(f"\n[{sp}]", flush=True)
        for m in rows:
            print(
                f"  {m['checkpoint']!s:5s} | {m['model_name']!s:18s} | "
                f"N={int(cast(int, m['n_races'])):2d} | "
                f"Top1={float(cast(float, m['winner_top1_acc'])):.3f} | "
                f"WinLL={float(cast(float, m['winner_logloss'])):.4f} | "
                f"PodBr={float(cast(float, m['podium_brier'])):.4f} | "
                f"PtsBr={float(cast(float, m['points_brier'])):.4f} | "
                f"Tau={float(cast(float, m['kendall_tau'])):.3f} | "
                f"StopMAE={float(cast(float, m['expected_stops_mae'])):.3f} | "
                f"ECEw={float(cast(float, m['ece_win'])):.4f}",
                flush=True,
            )


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Pre-race & live GP outcome benchmark harness.")
    parser.add_argument("--data-dir", type=Path, default=DEFAULT_DATA_DIR)
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT_PATH)
    parser.add_argument("--n-rollouts", type=int, default=400)
    parser.add_argument("--checkpoints", type=float, nargs="+", default=list(DEFAULT_CHECKPOINTS))
    parser.add_argument("--no-prerace", action="store_true")
    parser.add_argument("--causal-form", action="store_true")
    parser.add_argument("--no-causal-form", action="store_true")
    parser.add_argument("--no-set-transformer", action="store_true")
    parser.add_argument(
        "--all-cached",
        action="store_true",
        help="Compatibility flag (uses all cached splits).",
    )
    parser.add_argument(
        "--splits",
        nargs="+",
        choices=["holdout_2025", "reg_shift_2026"],
        default=["holdout_2025", "reg_shift_2026"],
    )
    parser.add_argument("--calibration", type=Path, default=None)
    args = parser.parse_args(argv)

    _ = args.all_cached
    cal_obj = (
        SimCalibrationParams.model_validate_json(args.calibration.read_text(encoding="utf-8"))
        if args.calibration is not None
        else None
    )
    report = run_race_outcome_benchmark(
        data_dir=args.data_dir,
        n_rollouts=args.n_rollouts,
        checkpoints=args.checkpoints,
        include_prerace=not args.no_prerace,
        use_causal_form=bool(args.causal_form) and not bool(args.no_causal_form),
        use_set_transformer=not args.no_set_transformer,
        splits=cast(Sequence[SplitFilter], args.splits),
        sim_cal=cal_obj,
    )
    _print_summary_table(report)

    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"\nSaved report -> {args.out}", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
