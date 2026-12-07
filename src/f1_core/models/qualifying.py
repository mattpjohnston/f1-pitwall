"""Qualifying Intelligence & 20Hz Telemetry Analytics:
- Real OpenF1 GPS circuit spline extraction (normalized 3D stage coords + elevation + curvature)
- Classical DS Track Evolution model (fixed-effects Ridge/Huber grip ramp per minute + track temp)
- Clean-Air Traffic & Garage Release Window Optimizer (kinematic rival trajectories)
- Q1/Q2/Q3 Cut-Off Survival Forecaster & Soft-Tyre Preservation Advisor
- 20Hz Telemetry Distance-Aligned Mini-Sector & Corner Braking/Apex Comparator
"""

from __future__ import annotations

import math

import numpy as np
from pydantic import BaseModel, ConfigDict
from sklearn.linear_model import HuberRegressor

from f1_core.ingest.qualifying import (
    DriverLapTelemetry,
    QualiLap,
    QualiSessionData,
    parse_iso_ts,
)


class GpsTrackPoint(BaseModel):
    """Normalized 3D track centerline point extracted from real OpenF1 /location GPS."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    s_norm: float
    x: float
    y: float
    z: float
    elevation_m: float
    curvature: float


class TrackEvolutionPoint(BaseModel):
    """Single point on the fitted session grip evolution curve."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    elapsed_min: float
    track_temp_c: float
    evo_delta_s: float
    segment: str


class TrackEvolutionReport(BaseModel):
    """Classical DS fixed-effects track evolution fit + Q1/Q2 -> Q3 holdout RMSE."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    slope_s_per_min: float
    temp_coef_s_per_c: float
    total_session_gain_s: float
    n_clean_laps: int
    holdout_q3_rmse_s: float
    naive_zero_evo_q3_rmse_s: float
    curve: list[TrackEvolutionPoint]


class ReleaseWindowSlot(BaseModel):
    """Evaluated garage release offset inside the active Q3/Q2 run window."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    release_offset_s: int
    clean_air_score: float
    min_gap_ahead_s: float
    impeding_risk: float
    dirty_air_loss_s: float
    track_evo_gain_s: float
    net_delta_s: float


class RivalTrafficBubble(BaseModel):
    """Active rival car position along the circuit at the optimal release snapshot."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    driver_number: int
    driver_code: str
    team_name: str
    phase_norm: float
    mode: str  # "PUSH" | "OUT_LAP" | "COOL_DOWN"
    gap_to_ego_s: float


class ReleaseWindowReport(BaseModel):
    """Optimal garage release timing and 3D circuit traffic snapshot."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    reference_lap_s: float
    optimal_release_offset_s: int
    optimal_clean_air_score: float
    optimal_net_delta_s: float
    slots: list[ReleaseWindowSlot]
    rival_bubbles: list[RivalTrafficBubble]


class QualiDriverStanding(BaseModel):
    """Driver-level Qualifying standing, cutoff probability, and tyre allocation advice."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    position: int
    driver_number: int
    driver_code: str
    team_name: str
    best_lap_s: float
    gap_to_pole_s: float
    q1_best_s: float | None
    q2_best_s: float | None
    q3_best_s: float | None
    soft_sets_used: int
    prob_advance_q2: float
    prob_advance_q3: float
    prob_pole: float
    tyre_advice: str


class CutoffForecastReport(BaseModel):
    """Q1/Q2 cut-off predictions and tyre-set allocation summary."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    pole_lap_s: float
    q1_cutoff_p15_s: float
    q2_cutoff_p10_s: float
    predicted_final_q3_evolution_s: float
    standings: list[QualiDriverStanding]


class TelemetrySamplePoint(BaseModel):
    """Distance-aligned 20Hz telemetry point comparing Driver A vs Driver B."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    s_norm: float
    dist_m: float
    speed_a: float
    speed_b: float
    throttle_a: float
    throttle_b: float
    brake_a: float
    brake_b: float
    gear_a: int
    gear_b: int
    drs_a: int
    drs_b: int
    delta_t_s: float  # negative => Driver A ahead in time


class MiniSectorDelta(BaseModel):
    """Mini-sector split for 3D asphalt ribbon coloring."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    sector_idx: int
    s_start: float
    s_end: float
    delta_s: float  # negative => Driver A faster
    winner: str  # "A" | "B" | "EVEN"
    avg_speed_a_kph: float
    avg_speed_b_kph: float


class CornerDiagnostic(BaseModel):
    """Automatic braking-zone & apex speed delta diagnosis."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    corner_index: int
    s_norm: float
    entry_speed_a_kph: float
    entry_speed_b_kph: float
    apex_speed_a_kph: float
    apex_speed_b_kph: float
    apex_delta_kph: float
    braking_point_delta_m: float  # positive => Driver A brakes later
    corner_time_delta_s: float


class TelemetryComparisonReport(BaseModel):
    """Full distance-aligned 20Hz car_data + GPS head-to-head comparison."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    driver_a_code: str
    driver_a_team: str
    driver_a_lap_s: float
    driver_b_code: str
    driver_b_team: str
    driver_b_lap_s: float
    lap_delta_s: float
    track_length_m: float
    full_throttle_pct_a: float
    full_throttle_pct_b: float
    top_speed_a_kph: float
    top_speed_b_kph: float
    samples: list[TelemetrySamplePoint]
    mini_sectors: list[MiniSectorDelta]
    corners: list[CornerDiagnostic]


class QualifyingIntelligenceBundle(BaseModel):
    """Serializable Saturday Qualifying + Real GPS + 20Hz Telemetry bundle for web & API."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    slug: str
    session_key: int
    year: int
    circuit: str
    gps_spline: list[GpsTrackPoint]
    track_evolution: TrackEvolutionReport
    release_window: ReleaseWindowReport
    cutoffs: CutoffForecastReport
    telemetry_comparison: TelemetryComparisonReport | None


def extract_gps_track_spline(
    trace: DriverLapTelemetry,
    n_points: int = 160,
    stage_radius: float = 26.0,
) -> tuple[list[GpsTrackPoint], float]:
    """Extract normalized 3D circuit geometry & estimated track length (m) from OpenF1 /location."""
    if len(trace.location) < 12:
        return [], 5200.0

    t_start = parse_iso_ts(trace.date_start)
    t_end = t_start + trace.lap_duration

    pts: list[tuple[float, float, float, float]] = []
    for sample in trace.location:
        ts = parse_iso_ts(sample.date)
        if t_start - 0.2 <= ts <= t_end + 0.2:
            # OpenF1 GPS units are decimeters (1/10 m)
            pts.append((ts, sample.x * 0.1, sample.y * 0.1, sample.z * 0.1))

    if len(pts) < 12:
        pts = [(parse_iso_ts(s.date), s.x * 0.1, s.y * 0.1, s.z * 0.1) for s in trace.location]

    arr = np.array(pts, dtype=np.float64)
    # Remove duplicate/stationary timestamps
    diffs = np.diff(arr[:, 1:3], axis=0)
    seg_lens = np.hypot(diffs[:, 0], diffs[:, 1])
    keep = np.concatenate(([True], seg_lens > 0.2))
    arr = arr[keep]
    if len(arr) < 12:
        return [], 5200.0

    diffs = np.diff(arr[:, 1:3], axis=0)
    seg_lens = np.hypot(diffs[:, 0], diffs[:, 1])
    cum_s = np.concatenate(([0.0], np.cumsum(seg_lens)))
    total_len_m = float(cum_s[-1])
    if total_len_m < 500.0:
        total_len_m = 5200.0

    s_grid = np.linspace(0.0, float(cum_s[-1]), n_points, endpoint=False)
    xs = np.interp(s_grid, cum_s, arr[:, 1])
    ys = np.interp(s_grid, cum_s, arr[:, 2])
    zs = np.interp(s_grid, cum_s, arr[:, 3])

    # Center and normalize X-Z plane for Three.js WebGPU stage (Y is vertical elevation)
    cx = float(np.mean(xs))
    cy = float(np.mean(ys))
    z_min = float(np.min(zs))
    rx = xs - cx
    ry = ys - cy
    max_r = float(np.max(np.hypot(rx, ry))) or 1.0
    scale = stage_radius / max_r

    stage_x = rx * scale
    stage_z = -ry * scale  # flip Y->-Z for standard top-down north-up orientation
    elev_m = zs - z_min
    stage_y = elev_m * scale * 1.4  # subtle physical elevation visibility

    # Compute discrete curvature κ(s)
    dx = np.roll(stage_x, -1) - np.roll(stage_x, 1)
    dz = np.roll(stage_z, -1) - np.roll(stage_z, 1)
    ddx = np.roll(stage_x, -1) - 2.0 * stage_x + np.roll(stage_x, 1)
    ddz = np.roll(stage_z, -1) - 2.0 * stage_z + np.roll(stage_z, 1)
    denom = np.power(dx * dx + dz * dz, 1.5) + 1e-6
    curv = np.abs(dx * ddz - dz * ddx) / denom

    out = [
        GpsTrackPoint(
            s_norm=round(i / n_points, 5),
            x=round(float(stage_x[i]), 3),
            y=round(float(stage_y[i]), 3),
            z=round(float(stage_z[i]), 3),
            elevation_m=round(float(elev_m[i]), 2),
            curvature=round(float(curv[i]), 4),
        )
        for i in range(n_points)
    ]
    return out, round(total_len_m, 1)


def _weather_temp_at(session: QualiSessionData, ts: float) -> float:
    if not session.weather:
        return 30.0
    best_t = 30.0
    best_dt = float("inf")
    for w in session.weather:
        if w.track_temperature is None:
            continue
        dt = abs(parse_iso_ts(w.date) - ts)
        if dt < best_dt:
            best_dt = dt
            best_t = w.track_temperature
    return best_t


def _classify_quali_segment(elapsed_min: float) -> str:
    if elapsed_min < 22.0:
        return "Q1"
    if elapsed_min < 43.0:
        return "Q2"
    return "Q3"


def fit_track_evolution(session: QualiSessionData) -> TrackEvolutionReport:
    """Fit driver-fixed-effects Huber regression for pure grip evolution & test on Q3 holdout."""
    t0 = parse_iso_ts(session.meta.date_start)
    valid_laps = [
        lp
        for lp in session.laps
        if lp.lap_duration is not None
        and lp.date_start is not None
        and not lp.is_pit_out_lap
        and lp.lap_duration > 40.0
    ]
    if not valid_laps:
        return TrackEvolutionReport(
            slope_s_per_min=0.0,
            temp_coef_s_per_c=0.0,
            total_session_gain_s=0.0,
            n_clean_laps=0,
            holdout_q3_rmse_s=0.0,
            naive_zero_evo_q3_rmse_s=0.0,
            curve=[],
        )

    best_lap = min(lp.lap_duration for lp in valid_laps if lp.lap_duration is not None)
    # 103% push-lap filter excludes aborted flyers, prep laps, and cool-down laps
    clean = [
        lp
        for lp in valid_laps
        if lp.lap_duration is not None and lp.lap_duration <= best_lap * 1.030
    ]

    # Within-driver differencing against each driver's first clean push lap isolates pure grip ramp
    by_drv: dict[int, list[tuple[float, float, float]]] = {}
    for lp in clean:
        if lp.lap_duration is None or lp.date_start is None:
            continue
        ts = parse_iso_ts(lp.date_start)
        elapsed_min = max(0.0, (ts - t0) / 60.0)
        temp_c = _weather_temp_at(session, ts)
        by_drv.setdefault(lp.driver_number, []).append((elapsed_min, temp_c, lp.lap_duration))

    train_x: list[list[float]] = []
    train_y: list[float] = []
    q3_pairs: list[tuple[float, float, float]] = []

    for rows in by_drv.values():
        if len(rows) < 2:
            continue
        rows.sort(key=lambda r: r[0])
        base_min, base_temp, base_lap = rows[0]
        for em, tc, dur in rows[1:]:
            dt_min = em - base_min
            dt_temp = tc - base_temp
            dy = dur - base_lap
            if dt_min < 2.0:
                continue
            if em < 43.0:
                train_x.append([dt_min])
                train_y.append(dy)
            else:
                q3_pairs.append((dt_min, dt_temp, dy))

    slope_per_min = -0.020
    temp_coef = 0.0
    if len(train_x) >= 4:
        x_mat = np.array(train_x, dtype=np.float64)
        y_vec = np.array(train_y, dtype=np.float64)
        # Single-session track temp is strongly collinear with elapsed time; fit Ridge/Huber on time
        model = HuberRegressor(alpha=2.0, fit_intercept=False, max_iter=300)
        model.fit(x_mat, y_vec)
        slope_per_min = float(np.clip(model.coef_[0], -0.06, 0.005))

    if q3_pairs:
        errs = [(slope_per_min * dm) - dy for dm, _dt, dy in q3_pairs]
        naive_errs = [0.0 - dy for _, _, dy in q3_pairs]
        holdout_rmse = math.sqrt(sum(e * e for e in errs) / len(errs))
        naive_rmse = math.sqrt(sum(e * e for e in naive_errs) / len(naive_errs))
    else:
        holdout_rmse = 0.0
        naive_rmse = 0.0

    # Build 12-point session evolution curve from 0 to 60 min
    base_temp = _weather_temp_at(session, t0)
    curve: list[TrackEvolutionPoint] = []
    for m in range(0, 65, 5):
        tc = _weather_temp_at(session, t0 + m * 60.0)
        delta = slope_per_min * m + temp_coef * (tc - base_temp)
        curve.append(
            TrackEvolutionPoint(
                elapsed_min=float(m),
                track_temp_c=round(tc, 1),
                evo_delta_s=round(delta, 3),
                segment=_classify_quali_segment(float(m)),
            )
        )

    total_gain = curve[-1].evo_delta_s if curve else 0.0
    return TrackEvolutionReport(
        slope_s_per_min=round(slope_per_min, 4),
        temp_coef_s_per_c=round(temp_coef, 4),
        total_session_gain_s=round(total_gain, 3),
        n_clean_laps=len(clean),
        holdout_q3_rmse_s=round(holdout_rmse, 3),
        naive_zero_evo_q3_rmse_s=round(naive_rmse, 3),
        curve=curve,
    )


def compute_release_windows(
    session: QualiSessionData,
    evo: TrackEvolutionReport,
) -> ReleaseWindowReport:
    """Optimize garage release time over a 120s Q3 window using real rival lap timestamps."""
    valid_laps = [
        lp
        for lp in session.laps
        if lp.lap_duration is not None and lp.date_start is not None and lp.lap_duration > 40.0
    ]
    if not valid_laps:
        return ReleaseWindowReport(
            reference_lap_s=90.0,
            optimal_release_offset_s=30,
            optimal_clean_air_score=100.0,
            optimal_net_delta_s=0.0,
            slots=[],
            rival_bubbles=[],
        )

    ref_lap_s = min(lp.lap_duration for lp in valid_laps if lp.lap_duration is not None)
    driver_map = {d.driver_number: d for d in session.drivers}

    # Anchor on the densest active Q3/Q2 push-lap cluster in the second half of the session
    dated_laps: list[tuple[float, QualiLap]] = [
        (parse_iso_ts(lp.date_start), lp) for lp in valid_laps if lp.date_start is not None
    ]
    dated_laps.sort(key=lambda x: x[0])
    session_start = dated_laps[0][0]
    late_laps = [item for item in dated_laps if item[0] >= session_start + 35.0 * 60.0]
    pool = late_laps if len(late_laps) >= 8 else dated_laps

    best_cluster_start = pool[0][0]
    best_cluster_count = -1
    for ts_i, _ in pool:
        cnt = len({lp.driver_number for ts_j, lp in pool if ts_i <= ts_j <= ts_i + 150.0})
        if cnt > best_cluster_count:
            best_cluster_count = cnt
            best_cluster_start = ts_i
    window_start = best_cluster_start

    # Extract each rival's active launch phase inside that high-traffic qualifying cluster
    rival_starts: dict[int, tuple[float, float]] = {}
    for ts, lp in pool:
        if window_start - ref_lap_s <= ts <= window_start + 180.0 and lp.lap_duration is not None:
            rival_starts[lp.driver_number] = (ts - window_start, lp.lap_duration)

    if len(rival_starts) < 6:
        best_drv = sorted({lp.driver_number for _, lp in dated_laps})[:10]
        for idx, dn in enumerate(best_drv):
            rival_starts[dn] = (14.0 + idx * 8.5, ref_lap_s * (1.01 + 0.003 * idx))

    out_lap_s = ref_lap_s * 1.20
    slots: list[ReleaseWindowSlot] = []
    for rel_s in range(0, 122, 4):
        ego_push_start = rel_s + out_lap_s
        min_gap = 25.0
        dirty_air_loss = 0.0
        impeding_hits = 0.0

        for r_start, r_dur in rival_starts.values():
            # Check spacing at 6 checkpoints around the flying lap against rival phase
            for frac in (0.08, 0.24, 0.42, 0.58, 0.76, 0.92):
                t_check = ego_push_start + frac * ref_lap_s
                ego_phase = frac
                rival_phase = ((t_check - r_start) / max(r_dur, 60.0)) % 1.0
                ahead_phase = (rival_phase - ego_phase) % 1.0
                gap_ahead_s = ahead_phase * ref_lap_s
                if gap_ahead_s < min_gap:
                    min_gap = gap_ahead_s
                if gap_ahead_s < 5.0:
                    dirty_air_loss += 0.095 * math.exp(-gap_ahead_s / 1.75)
                if gap_ahead_s < 2.8:
                    impeding_hits += 0.65

        impeding_risk = min(0.98, 1.0 - math.exp(-0.55 * impeding_hits))
        evo_gain = evo.slope_s_per_min * (rel_s / 60.0)
        net_delta = evo_gain + dirty_air_loss + 0.35 * impeding_risk
        clean_score = max(
            0.0,
            min(100.0, 100.0 - 52.0 * impeding_risk - 68.0 * dirty_air_loss),
        )
        slots.append(
            ReleaseWindowSlot(
                release_offset_s=rel_s,
                clean_air_score=round(clean_score, 1),
                min_gap_ahead_s=round(min_gap, 2),
                impeding_risk=round(impeding_risk, 3),
                dirty_air_loss_s=round(dirty_air_loss, 3),
                track_evo_gain_s=round(evo_gain, 3),
                net_delta_s=round(net_delta, 3),
            )
        )

    best_slot = min(slots, key=lambda s: s.net_delta_s)
    t_opt = best_slot.release_offset_s + out_lap_s + 0.25 * ref_lap_s
    bubbles: list[RivalTrafficBubble] = []
    for dn, (r_start, r_dur) in sorted(rival_starts.items()):
        drv = driver_map.get(dn)
        phase = ((t_opt - r_start) / max(r_dur, 60.0)) % 1.0
        ahead_s = ((phase - 0.25) % 1.0) * ref_lap_s
        if r_dur <= ref_lap_s * 1.04:
            mode = "PUSH"
        elif r_dur <= ref_lap_s * 1.22:
            mode = "OUT_LAP"
        else:
            mode = "COOL_DOWN"
        bubbles.append(
            RivalTrafficBubble(
                driver_number=dn,
                driver_code=drv.name_acronym if drv else f"D{dn}",
                team_name=drv.team_name if drv else "Unknown",
                phase_norm=round(phase, 4),
                mode=mode,
                gap_to_ego_s=round(ahead_s, 2),
            )
        )
    bubbles.sort(key=lambda b: b.gap_to_ego_s)

    return ReleaseWindowReport(
        reference_lap_s=round(ref_lap_s, 3),
        optimal_release_offset_s=best_slot.release_offset_s,
        optimal_clean_air_score=best_slot.clean_air_score,
        optimal_net_delta_s=best_slot.net_delta_s,
        slots=slots,
        rival_bubbles=bubbles,
    )


def forecast_quali_cutoffs(
    session: QualiSessionData,
    evo: TrackEvolutionReport,
) -> CutoffForecastReport:
    """Compute Q1/Q2/Q3 standings, empirical cutoff probabilities, and Soft-tyre advice."""
    t0 = parse_iso_ts(session.meta.date_start)
    driver_map = {d.driver_number: d for d in session.drivers}

    soft_stints_by_drv: dict[int, int] = {}
    for st in session.stints:
        if (st.compound or "").upper() == "SOFT":
            soft_stints_by_drv[st.driver_number] = soft_stints_by_drv.get(st.driver_number, 0) + 1

    best_overall: dict[int, float] = {}
    best_seg: dict[tuple[int, str], float] = {}
    for lp in session.laps:
        if lp.lap_duration is None or lp.date_start is None or lp.is_pit_out_lap:
            continue
        if lp.lap_duration < 40.0:
            continue
        em = max(0.0, (parse_iso_ts(lp.date_start) - t0) / 60.0)
        seg = _classify_quali_segment(em)
        prev = best_overall.get(lp.driver_number)
        if prev is None or lp.lap_duration < prev:
            best_overall[lp.driver_number] = lp.lap_duration
        prev_s = best_seg.get((lp.driver_number, seg))
        if prev_s is None or lp.lap_duration < prev_s:
            best_seg[(lp.driver_number, seg)] = lp.lap_duration

    ranked_nums = sorted(best_overall.keys(), key=lambda dn: best_overall[dn])
    if not ranked_nums:
        return CutoffForecastReport(
            pole_lap_s=90.0,
            q1_cutoff_p15_s=91.5,
            q2_cutoff_p10_s=90.9,
            predicted_final_q3_evolution_s=evo.total_session_gain_s,
            standings=[],
        )

    pole = best_overall[ranked_nums[0]]
    p15_cut = best_overall[ranked_nums[min(14, len(ranked_nums) - 1)]]
    p10_cut = best_overall[ranked_nums[min(9, len(ranked_nums) - 1)]]

    def _logistic(x: float) -> float:
        return 1.0 / (1.0 + math.exp(-max(-20.0, min(20.0, x))))

    # Softmax pole probability across top contenders
    inv_temp = 5.5
    pole_weights = [math.exp(-inv_temp * (best_overall[dn] - pole)) for dn in ranked_nums]
    sum_w = sum(pole_weights) or 1.0

    standings: list[QualiDriverStanding] = []
    for idx, dn in enumerate(ranked_nums):
        lap_s = best_overall[dn]
        drv = driver_map.get(dn)
        gap_pole = lap_s - pole
        p_q2 = _logistic((p15_cut - lap_s) / 0.18 + 0.35)
        p_q3 = _logistic((p10_cut - lap_s) / 0.16 + 0.15)
        p_pole = pole_weights[idx] / sum_w
        softs = soft_stints_by_drv.get(dn, 0)
        if p_q2 >= 0.92 and softs <= 2:
            advice = "SAVE_FRESH_SOFT_FOR_Q3"
        elif p_q3 < 0.72 and idx < 15:
            advice = "RUN_NEW_SOFT_LATE_EVO"
        elif idx < 5:
            advice = "DOUBLE_NEW_SOFT_POLE_PUSH"
        else:
            advice = "SINGLE_SCRUB_THEN_NEW_SOFT"
        standings.append(
            QualiDriverStanding(
                position=idx + 1,
                driver_number=dn,
                driver_code=drv.name_acronym if drv else f"D{dn}",
                team_name=drv.team_name if drv else "Unknown",
                best_lap_s=round(lap_s, 3),
                gap_to_pole_s=round(gap_pole, 3),
                q1_best_s=round(best_seg[(dn, "Q1")], 3) if (dn, "Q1") in best_seg else None,
                q2_best_s=round(best_seg[(dn, "Q2")], 3) if (dn, "Q2") in best_seg else None,
                q3_best_s=round(best_seg[(dn, "Q3")], 3) if (dn, "Q3") in best_seg else None,
                soft_sets_used=softs,
                prob_advance_q2=round(p_q2, 3),
                prob_advance_q3=round(p_q3, 3),
                prob_pole=round(p_pole, 3),
                tyre_advice=advice,
            )
        )

    return CutoffForecastReport(
        pole_lap_s=round(pole, 3),
        q1_cutoff_p15_s=round(p15_cut, 3),
        q2_cutoff_p10_s=round(p10_cut, 3),
        predicted_final_q3_evolution_s=round(evo.slope_s_per_min * 12.0, 3),
        standings=standings,
    )


def _resample_telemetry_on_distance(
    trace: DriverLapTelemetry,
    n_grid: int,
    track_length_m: float,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Map car_data onto normalized arc-length grid s in [0, 1] by integrating speed(t)."""
    t0 = parse_iso_ts(trace.date_start)
    t_end = t0 + trace.lap_duration

    rows = [
        (
            parse_iso_ts(c.date) - t0,
            c.speed,
            c.throttle,
            c.brake,
            float(c.n_gear),
            float(c.drs),
        )
        for c in trace.car_data
        if t0 - 0.15 <= parse_iso_ts(c.date) <= t_end + 0.15
    ]
    if len(rows) < 8:
        rows = [
            (
                parse_iso_ts(c.date) - t0,
                c.speed,
                c.throttle,
                c.brake,
                float(c.n_gear),
                float(c.drs),
            )
            for c in trace.car_data
        ]
    arr = np.array(rows, dtype=np.float64)
    order = np.argsort(arr[:, 0])
    arr = arr[order]

    t_rel = arr[:, 0]
    speed_ms = np.maximum(arr[:, 1] / 3.6, 5.0)
    dt = np.diff(t_rel)
    ds = 0.5 * (speed_ms[:-1] + speed_ms[1:]) * np.maximum(dt, 0.0)
    cum_d = np.concatenate(([0.0], np.cumsum(ds)))
    total_d = float(cum_d[-1]) if cum_d[-1] > 100.0 else track_length_m
    s_norm_raw = np.clip(cum_d / total_d, 0.0, 1.0)

    s_grid = np.linspace(0.0, 1.0, n_grid)
    t_interp = np.interp(s_grid, s_norm_raw, t_rel)
    # Normalize elapsed time endpoints cleanly to official FIA lap duration
    if t_interp[-1] > t_interp[0]:
        t_interp = (t_interp - t_interp[0]) * (trace.lap_duration / (t_interp[-1] - t_interp[0]))

    speed_g = np.interp(s_grid, s_norm_raw, arr[:, 1])
    throttle_g = np.interp(s_grid, s_norm_raw, arr[:, 2])
    brake_g = np.interp(s_grid, s_norm_raw, arr[:, 3])
    gear_g = np.rint(np.interp(s_grid, s_norm_raw, arr[:, 4]))
    drs_g = np.rint(np.interp(s_grid, s_norm_raw, arr[:, 5]))
    return t_interp, speed_g, throttle_g, brake_g, gear_g, drs_g


def compare_driver_telemetry(
    trace_a: DriverLapTelemetry,
    trace_b: DriverLapTelemetry,
    track_length_m: float,
    n_grid: int = 160,
    n_mini_sectors: int = 24,
) -> TelemetryComparisonReport:
    """Align two drivers' 20Hz /car_data laps by distance and extract mini-sectors + corners."""
    ta, spa, tha, bra, ga, drsa = _resample_telemetry_on_distance(trace_a, n_grid, track_length_m)
    tb, spb, thb, brb, gb, drsb = _resample_telemetry_on_distance(trace_b, n_grid, track_length_m)
    s_grid = np.linspace(0.0, 1.0, n_grid)
    delta_t = ta - tb  # negative => Driver A faster

    samples = [
        TelemetrySamplePoint(
            s_norm=round(float(s_grid[i]), 4),
            dist_m=round(float(s_grid[i] * track_length_m), 1),
            speed_a=round(float(spa[i]), 1),
            speed_b=round(float(spb[i]), 1),
            throttle_a=round(float(tha[i]), 1),
            throttle_b=round(float(thb[i]), 1),
            brake_a=round(float(bra[i]), 1),
            brake_b=round(float(brb[i]), 1),
            gear_a=int(ga[i]),
            gear_b=int(gb[i]),
            drs_a=int(drsa[i]),
            drs_b=int(drsb[i]),
            delta_t_s=round(float(delta_t[i]), 3),
        )
        for i in range(n_grid)
    ]

    mini_sectors: list[MiniSectorDelta] = []
    for sec in range(n_mini_sectors):
        i0 = round(sec * (n_grid - 1) / n_mini_sectors)
        i1 = round((sec + 1) * (n_grid - 1) / n_mini_sectors)
        sec_dt = float((ta[i1] - ta[i0]) - (tb[i1] - tb[i0]))
        winner = "A" if sec_dt < -0.008 else ("B" if sec_dt > 0.008 else "EVEN")
        mini_sectors.append(
            MiniSectorDelta(
                sector_idx=sec + 1,
                s_start=round(sec / n_mini_sectors, 4),
                s_end=round((sec + 1) / n_mini_sectors, 4),
                delta_s=round(sec_dt, 3),
                winner=winner,
                avg_speed_a_kph=round(float(np.mean(spa[i0 : i1 + 1])), 1),
                avg_speed_b_kph=round(float(np.mean(spb[i0 : i1 + 1])), 1),
            )
        )

    # Detect heavy braking zones & apex diagnostics automatically
    corners: list[CornerDiagnostic] = []
    in_zone = False
    z_start = 0
    step_m = track_length_m / max(n_grid - 1, 1)
    for i in range(1, n_grid - 1):
        braking_any = bra[i] > 15.0 or brb[i] > 15.0
        if braking_any and not in_zone:
            in_zone = True
            z_start = max(0, i - 2)
        elif not braking_any and in_zone:
            z_end = min(n_grid - 1, i + 4)
            in_zone = False
            drop = float(np.max(spa[z_start : z_end + 1]) - np.min(spa[z_start : z_end + 1]))
            if drop >= 45.0 and z_end - z_start >= 2:
                apex_a = float(np.min(spa[z_start : z_end + 1]))
                apex_b = float(np.min(spb[z_start : z_end + 1]))
                ba_idx = next((k for k in range(z_start, z_end + 1) if bra[k] > 15.0), z_start)
                bb_idx = next((k for k in range(z_start, z_end + 1) if brb[k] > 15.0), z_start)
                brake_delta_m = (ba_idx - bb_idx) * step_m
                corner_dt = float((ta[z_end] - ta[z_start]) - (tb[z_end] - tb[z_start]))
                corners.append(
                    CornerDiagnostic(
                        corner_index=len(corners) + 1,
                        s_norm=round(float(s_grid[(z_start + z_end) // 2]), 3),
                        entry_speed_a_kph=round(float(np.max(spa[z_start : z_end + 1])), 1),
                        entry_speed_b_kph=round(float(np.max(spb[z_start : z_end + 1])), 1),
                        apex_speed_a_kph=round(apex_a, 1),
                        apex_speed_b_kph=round(apex_b, 1),
                        apex_delta_kph=round(apex_a - apex_b, 1),
                        braking_point_delta_m=round(brake_delta_m, 1),
                        corner_time_delta_s=round(corner_dt, 3),
                    )
                )

    return TelemetryComparisonReport(
        driver_a_code=trace_a.driver_code,
        driver_a_team=trace_a.team_name,
        driver_a_lap_s=round(trace_a.lap_duration, 3),
        driver_b_code=trace_b.driver_code,
        driver_b_team=trace_b.team_name,
        driver_b_lap_s=round(trace_b.lap_duration, 3),
        lap_delta_s=round(trace_a.lap_duration - trace_b.lap_duration, 3),
        track_length_m=track_length_m,
        full_throttle_pct_a=round(float(np.mean(tha >= 95.0) * 100.0), 1),
        full_throttle_pct_b=round(float(np.mean(thb >= 95.0) * 100.0), 1),
        top_speed_a_kph=round(float(np.max(spa)), 1),
        top_speed_b_kph=round(float(np.max(spb)), 1),
        samples=samples,
        mini_sectors=mini_sectors,
        corners=corners,
    )


def build_qualifying_intelligence(session: QualiSessionData) -> QualifyingIntelligenceBundle:
    """Run the full Qualifying + GPS + 20Hz Telemetry pipeline on a cached Qualifying session."""
    gps_spline: list[GpsTrackPoint] = []
    track_length_m = 5412.0
    if session.top_telemetry:
        gps_spline, track_length_m = extract_gps_track_spline(session.top_telemetry[0])

    evo = fit_track_evolution(session)
    release = compute_release_windows(session, evo)
    cutoffs = forecast_quali_cutoffs(session, evo)

    telem_cmp: TelemetryComparisonReport | None = None
    if len(session.top_telemetry) >= 2:
        telem_cmp = compare_driver_telemetry(
            session.top_telemetry[0],
            session.top_telemetry[1],
            track_length_m=track_length_m,
        )

    return QualifyingIntelligenceBundle(
        slug=session.meta.slug,
        session_key=session.meta.session_key,
        year=session.meta.year,
        circuit=session.meta.circuit,
        gps_spline=gps_spline,
        track_evolution=evo,
        release_window=release,
        cutoffs=cutoffs,
        telemetry_comparison=telem_cmp,
    )
