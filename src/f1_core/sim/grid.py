"""Causal 20-car simulator contracts and snapshot grid builder."""

from __future__ import annotations

import math
from dataclasses import dataclass
from pathlib import Path
from typing import Literal, assert_never

import numpy as np
from pydantic import BaseModel, ConfigDict, Field, field_validator

from f1_core.core.events import LapEvent, PitEvent, RaceControlEvent, WeatherEvent
from f1_core.core.penalties import CausalPenaltyTracker
from f1_core.core.snapshot import classify_track_status_event
from f1_core.core.types import DRY_COMPOUNDS, WET_COMPOUNDS, LapRecord, RaceData
from f1_core.ingest.loader import build_event_stream
from f1_core.ingest.manifest import resolve_race_dir
from f1_core.ingest.practice import compute_weekend_tyre_allocation, load_practice_priors
from f1_core.ingest.schemas import load_laps_json
from f1_core.models.dnf_hazard import DNFHazardModelBundle
from f1_core.models.ml7_pace import ML7PaceBundle, _StintSeqTracker
from f1_core.models.overtake import OvertakeModelBundle
from f1_core.models.pace_bayes import HierarchicalOnlineForecaster, PriorParams
from f1_core.models.pit_policy import (
    DEFAULT_FIELD_HARD_PIT_SHARE,
    DEFAULT_FIELD_MEDIUM_PIT_SHARE,
    DRY_COMPOUND_CLASSES,
    DryCompound,
    PitPolicyBundle,
)
from f1_core.models.prerace_priors import CircuitPreRacePriors
from f1_core.models.sc_hazard import SCHazardModelBundle
from f1_core.models.sc_timing import NeuralHawkesBundle, SCTimingModelBundle

COMPOUND_TO_CODE: dict[str, int] = {
    "SOFT": 0,
    "MEDIUM": 1,
    "HARD": 2,
    "INTERMEDIATE": 3,
    "WET": 4,
}
DEFAULT_ST_SPEED_KPH = 315.0


def compound_code(compound: str) -> int:
    return COMPOUND_TO_CODE.get(compound.upper(), 1)


class SimCarInitialState(BaseModel):
    """Strictly causal per-car state at the simulation decision cutoff."""

    model_config = ConfigDict(frozen=True, extra="forbid", allow_inf_nan=False)

    driver_number: int = Field(ge=1, le=99)
    driver_code: str = Field(min_length=1, max_length=8)
    team_name: str = Field(min_length=1)
    lap_number: int = Field(ge=1)
    cum_time_s: float = Field(allow_inf_nan=False)
    compound: str = Field(min_length=1)
    tyre_age: int = Field(ge=0)
    stint_number: int = Field(ge=1)
    stops_completed: int = Field(ge=0)
    used_soft: bool
    used_medium: bool
    used_hard: bool
    used_wet_ever: bool = False
    start_compound: str = Field(min_length=1)
    alpha_mean: float = Field(gt=30.0, lt=200.0, allow_inf_nan=False)
    alpha_std: float = Field(ge=0.0, allow_inf_nan=False)
    beta_mean: float = Field(ge=-0.2, le=0.6, allow_inf_nan=False)
    beta_std: float = Field(ge=0.0, allow_inf_nan=False)
    alpha_beta_cov: float = Field(allow_inf_nan=False)
    unserved_penalty_s: float = Field(ge=0.0, allow_inf_nan=False)
    has_unserved_drive_through: bool = False
    st_speed_kph: float = Field(default=DEFAULT_ST_SPEED_KPH, gt=150.0, lt=400.0)
    pace_drop_last_3: float = Field(default=0.0, allow_inf_nan=False)
    stuck_in_traffic_laps: int = Field(default=0, ge=0)
    last_pit_lap: int = -99
    latent_pace_s: float | None = Field(default=None, gt=30.0, lt=200.0, allow_inf_nan=False)
    dnf_rate_per_lap: float = Field(default=0.0, ge=0.0, le=0.08, allow_inf_nan=False)
    rem_new_soft: int = Field(default=1, ge=0, le=8)
    rem_new_medium: int = Field(default=1, ge=0, le=4)
    rem_new_hard: int = Field(default=1, ge=0, le=2)


class SimInitialGrid(BaseModel):
    """Strictly causal full-field snapshot used to seed coupled 20-car rollouts."""

    model_config = ConfigDict(frozen=True, extra="forbid", allow_inf_nan=False)

    session_key: int = Field(ge=1)
    year: int = Field(ge=2018, le=2035)
    circuit: str = Field(min_length=1)
    decision_lap: int = Field(ge=1)
    total_laps: int = Field(ge=2)
    track_temp: float = Field(ge=-20.0, le=90.0, allow_inf_nan=False)
    rainfall: int = Field(ge=0, le=1)
    is_neutralized_now: bool = False
    laps_since_neutralized: int = Field(default=0, ge=0)
    circuit_overtake_rate: float = Field(default=0.08, ge=0.0, le=1.0, allow_inf_nan=False)
    circuit_sc_rate: float = Field(default=0.03, ge=0.0, le=1.0, allow_inf_nan=False)
    pit_lane_loss_s: float = Field(gt=5.0, lt=60.0, allow_inf_nan=False)
    out_lap_penalty_s: float = Field(ge=-2.0, le=15.0, allow_inf_nan=False)
    pit_stop_std_s: float = Field(ge=0.0, le=10.0, allow_inf_nan=False)
    out_lap_penalty_std_s: float = Field(ge=0.0, le=10.0, allow_inf_nan=False)
    fuel_burn_s_per_lap: float = Field(ge=0.0, le=0.3, allow_inf_nan=False)
    obs_std_s: float = Field(gt=0.0, le=5.0, allow_inf_nan=False)
    sc_base_per_lap: float = Field(default=0.025, ge=0.0, le=0.5, allow_inf_nan=False)
    wet_to_dry_pace_gain_s: float = Field(default=-4.0, le=0.0, allow_inf_nan=False)
    field_hard_pit_share: float = Field(
        default=DEFAULT_FIELD_HARD_PIT_SHARE, ge=0.0, le=1.0, allow_inf_nan=False
    )
    field_medium_pit_share: float = Field(
        default=DEFAULT_FIELD_MEDIUM_PIT_SHARE, ge=0.0, le=1.0, allow_inf_nan=False
    )
    compound_offset_vs_medium: dict[str, float]
    pooled_compound_slope_mean: dict[str, float]
    pooled_compound_slope_std: dict[str, float]
    prev_sc_count: int = Field(default=0, ge=0)
    laps_since_sc: int | None = Field(default=None, ge=0)
    rain_transition_prob: float = Field(default=0.0, ge=0.0, le=0.2, allow_inf_nan=False)
    dry_transition_prob: float = Field(default=0.03, ge=0.0, le=0.2, allow_inf_nan=False)
    viable_laps_dry: list[float] = Field(default_factory=lambda: [22.0, 32.0, 42.0])
    wetness_state: int = Field(default=0, ge=0, le=2)
    wet_trans_matrix: list[list[float]] = Field(
        default_factory=lambda: [
            [0.996, 0.003, 0.001],
            [0.140, 0.780, 0.080],
            [0.015, 0.095, 0.890],
        ]
    )
    neural_sc_lap_hazards: list[float] = Field(default_factory=list)
    cars: list[SimCarInitialState] = Field(min_length=2)


class TargetPitAction(BaseModel):
    """Forced counterfactual pit action for one target car (or multiple explicit overrides)."""

    model_config = ConfigDict(frozen=True, extra="forbid", allow_inf_nan=False)

    driver_number: int = Field(ge=1, le=99)
    pit_lap: int | None = Field(default=None, ge=1)
    next_compound: DryCompound | None = None
    label: Literal["ACTUAL_PIT_LAP_SIMULATED", "SIMULATED_COUNTERFACTUAL"] = (
        "SIMULATED_COUNTERFACTUAL"
    )


class SimRolloutSummary(BaseModel):
    """Aggregated distribution metrics across N coupled 20-car Monte Carlo rollouts."""

    model_config = ConfigDict(frozen=True, extra="forbid", allow_inf_nan=False)

    driver_number: int = Field(ge=1, le=99)
    driver_code: str = Field(min_length=1, max_length=8)
    action_label: Literal["ACTUAL_PIT_LAP_SIMULATED", "SIMULATED_COUNTERFACTUAL"]
    candidate_pit_lap: int | None = Field(default=None, ge=1)
    next_compound: DryCompound | None = None
    n_rollouts: int = Field(ge=1)
    horizon_end_lap: int = Field(ge=1)
    runtime_ms: float = Field(ge=0.0, allow_inf_nan=False)
    expected_finish_pos: float = Field(ge=1.0, le=25.0, allow_inf_nan=False)
    p10_finish_pos: float = Field(ge=1.0, le=25.0, allow_inf_nan=False)
    p50_finish_pos: float = Field(ge=1.0, le=25.0, allow_inf_nan=False)
    p90_finish_pos: float = Field(ge=1.0, le=25.0, allow_inf_nan=False)
    expected_points: float = Field(ge=0.0, le=25.0, allow_inf_nan=False)
    prob_win: float = Field(ge=0.0, le=1.0, allow_inf_nan=False)
    prob_podium: float = Field(ge=0.0, le=1.0, allow_inf_nan=False)
    prob_points: float = Field(ge=0.0, le=1.0, allow_inf_nan=False)
    finish_pos_probs: dict[int, float]
    expected_gap_to_winner_s: float = Field(ge=0.0, allow_inf_nan=False)
    expected_traffic_delay_s: float = Field(ge=0.0, allow_inf_nan=False)
    prob_sc_pit_discount: float = Field(ge=0.0, le=1.0, allow_inf_nan=False)
    rival_cover_rate: float = Field(ge=0.0, le=1.0, allow_inf_nan=False)

    @field_validator("finish_pos_probs")
    @classmethod
    def _validate_pos_probs(cls, value: dict[int, float]) -> dict[int, float]:
        if not value:
            raise ValueError("finish_pos_probs must not be empty")
        total = 0.0
        for pos, prob in value.items():
            if pos < 1 or pos > 25 or not math.isfinite(prob) or not (0.0 <= prob <= 1.0):
                raise ValueError(f"Invalid finish_pos_probs entry {pos}: {prob}")
            total += prob
        if abs(total - 1.0) > 1e-4:
            raise ValueError(f"finish_pos_probs must sum to 1.0 within 1e-4, got {total:.6f}")
        return value


class SensitivityEntry(BaseModel):
    """Effect of perturbing one unobserved strategy assumption on optimal pit lap and points."""

    model_config = ConfigDict(frozen=True, extra="forbid", allow_inf_nan=False)

    perturbation: str = Field(min_length=1)
    best_pit_lap: int | None
    best_expected_points: float = Field(ge=0.0, le=25.0, allow_inf_nan=False)
    delta_best_points_vs_baseline: float = Field(allow_inf_nan=False)
    optimal_lap_shift: int


class PitWindowRegretCurve(BaseModel):
    """Full pit-window counterfactual sweep with CRN regret and sensitivity decomposition."""

    model_config = ConfigDict(frozen=True, extra="forbid", allow_inf_nan=False)

    session_key: int = Field(ge=1)
    year: int = Field(ge=2018, le=2035)
    circuit: str = Field(min_length=1)
    driver_number: int = Field(ge=1, le=99)
    driver_code: str = Field(min_length=1, max_length=8)
    decision_lap: int = Field(ge=1)
    actual_pit_lap: int | None = Field(default=None, ge=1)
    horizon_end_lap: int = Field(ge=1)
    n_rollouts: int = Field(ge=1)
    best_pit_lap: int | None
    best_expected_points: float = Field(ge=0.0, le=25.0, allow_inf_nan=False)
    options: list[SimRolloutSummary] = Field(min_length=1)
    regret_points_by_option: list[float]
    prob_better_pos_than_actual_by_option: list[float]
    sensitivity: list[SensitivityEntry] = Field(default_factory=list)


class JointStrategyOption(BaseModel):
    """Ranked 1-stop vs 2-stop candidate strategy evaluated under shared CRN."""

    model_config = ConfigDict(frozen=True, extra="forbid", allow_inf_nan=False)

    plan_label: str = Field(min_length=1)
    stop1_lap: int = Field(ge=1)
    stop1_compound: DryCompound
    stop2_lap: int | None = Field(default=None, ge=1)
    stop2_compound: DryCompound | None = None
    expected_finish_pos: float = Field(ge=1.0, le=25.0, allow_inf_nan=False)
    expected_points: float = Field(ge=0.0, le=25.0, allow_inf_nan=False)
    prob_podium: float = Field(ge=0.0, le=1.0, allow_inf_nan=False)
    expected_traffic_delay_s: float = Field(ge=0.0, allow_inf_nan=False)


class NashDuelCell(BaseModel):
    """Single (ego_lap, rival_lap) coupled CRN payoff cell in a 2-car strategic pit duel."""

    model_config = ConfigDict(frozen=True, extra="forbid", allow_inf_nan=False)

    ego_pit_lap: int | None
    rival_pit_lap: int | None
    ego_expected_points: float = Field(ge=0.0, le=25.0, allow_inf_nan=False)
    rival_expected_points: float = Field(ge=0.0, le=25.0, allow_inf_nan=False)
    combined_points: float = Field(ge=0.0, le=50.0, allow_inf_nan=False)
    ego_expected_pos: float = Field(ge=1.0, le=25.0, allow_inf_nan=False)
    rival_expected_pos: float = Field(ge=1.0, le=25.0, allow_inf_nan=False)
    prob_ego_ahead: float = Field(ge=0.0, le=1.0, allow_inf_nan=False)


class NashPitDuelResult(BaseModel):
    """Full Stackelberg + Mixed Nash + Cooperative Teammate Split pit-duel output."""

    model_config = ConfigDict(frozen=True, extra="forbid", allow_inf_nan=False)

    session_key: int
    circuit: str
    decision_lap: int
    ego_driver_number: int
    ego_driver_code: str
    rival_driver_number: int
    rival_driver_code: str
    same_team: bool
    next_compound: str
    n_rollouts: int
    runtime_ms: float
    candidate_laps: list[int | None]
    cells: list[NashDuelCell]
    nash_ego_weights: list[float]
    nash_rival_weights: list[float]
    nash_ego_expected_points: float
    nash_rival_expected_points: float
    stackelberg_ego_lap: int | None
    stackelberg_rival_response_lap: int | None
    stackelberg_ego_points: float
    stackelberg_prob_ego_ahead: float
    cooperative_ego_lap: int | None
    cooperative_rival_lap: int | None
    cooperative_combined_points: float


class LiveDriverForecast(BaseModel):
    """Per-driver live Grand Prix finish distribution from a coupled 20-car rollout."""

    model_config = ConfigDict(frozen=True, extra="forbid", allow_inf_nan=False)

    driver_number: int = Field(ge=1, le=99)
    driver_code: str = Field(min_length=1)
    team_name: str = Field(min_length=1)
    current_position: int = Field(ge=1, le=25)
    current_gap_to_leader_s: float = Field(ge=0.0, allow_inf_nan=False)
    compound: str = Field(min_length=1)
    tyre_age: int = Field(ge=0)
    stops_completed: int = Field(ge=0)
    needs_mandatory_stop: bool
    expected_finish_pos: float = Field(ge=1.0, le=25.0, allow_inf_nan=False)
    p10_finish_pos: float = Field(ge=1.0, le=25.0, allow_inf_nan=False)
    p50_finish_pos: float = Field(ge=1.0, le=25.0, allow_inf_nan=False)
    p90_finish_pos: float = Field(ge=1.0, le=25.0, allow_inf_nan=False)
    expected_points: float = Field(ge=0.0, le=25.0, allow_inf_nan=False)
    expected_gap_to_winner_s: float = Field(ge=0.0, allow_inf_nan=False)
    expected_stops_remaining: float = Field(ge=0.0, allow_inf_nan=False)
    prob_win: float = Field(ge=0.0, le=1.0, allow_inf_nan=False)
    prob_podium: float = Field(ge=0.0, le=1.0, allow_inf_nan=False)
    prob_points: float = Field(ge=0.0, le=1.0, allow_inf_nan=False)
    prob_win_green: float = Field(ge=0.0, le=1.0, allow_inf_nan=False)
    prob_win_sc: float = Field(ge=0.0, le=1.0, allow_inf_nan=False)
    position_delta_vs_now: float = Field(allow_inf_nan=False)


class LiveRaceFieldForecast(BaseModel):
    """Real-time full 20-car Grand Prix finish forecast fusing all causal ML models."""

    model_config = ConfigDict(frozen=True, extra="forbid", allow_inf_nan=False)

    session_key: int
    year: int
    circuit: str
    current_lap: int
    total_laps: int
    laps_remaining: int = Field(ge=0)
    n_rollouts: int = Field(ge=1)
    runtime_ms: float = Field(ge=0.0, allow_inf_nan=False)
    sc_rollout_rate: float = Field(ge=0.0, le=1.0, allow_inf_nan=False)
    models_active: list[str]
    leader_code: str
    projected_winner_code: str
    projected_winner_prob: float = Field(ge=0.0, le=1.0, allow_inf_nan=False)
    drivers: list[LiveDriverForecast]


class SimCalibrationParams(BaseModel):
    """End-to-end rollout noise and policy multipliers fitted strictly on <=2024 OOF."""

    model_config = ConfigDict(frozen=True, extra="forbid", allow_inf_nan=False)

    alpha_std_scale: float = Field(default=1.0, gt=0.1, le=5.0)
    beta_std_scale: float = Field(default=1.0, gt=0.1, le=5.0)
    lap_noise_scale: float = Field(default=1.0, gt=0.1, le=5.0)
    pit_prob_scale: float = Field(default=1.0, ge=0.1, le=3.0)
    overtake_logit_shift: float = Field(default=0.0, ge=-3.0, le=3.0)
    sc_compress_factor: float = Field(default=0.55, ge=0.1, le=1.0)
    dnf_rate_scale: float = Field(default=1.0, ge=0.0, le=4.0)
    prerace_quali_elasticity: float = Field(default=0.68, ge=0.2, le=1.5)
    prerace_hist_blend: float = Field(default=0.0, ge=0.0, le=0.75)
    win_prob_temp: float = Field(default=1.0, gt=0.2, le=4.0)
    win_smooth_eps: float = Field(default=0.0, ge=0.0, le=0.10)
    pod_prob_temp: float = Field(default=1.0, gt=0.2, le=4.0)
    pts_prob_temp: float = Field(default=1.0, gt=0.2, le=4.0)
    prerace_win_temp: float = Field(default=1.0, gt=0.2, le=4.0)
    prerace_win_eps: float = Field(default=0.0, ge=0.0, le=0.10)
    prerace_pod_temp: float = Field(default=1.0, gt=0.2, le=4.0)
    prerace_pts_temp: float = Field(default=1.0, gt=0.2, le=4.0)
    live_trackpos_blend: float = Field(default=0.0, ge=0.0, le=0.6)
    live_trackpos_tau: float = Field(default=8.0, ge=2.0, le=30.0)
    ml7_pace_blend: float = Field(default=0.0, ge=0.0, le=1.0)
    set_transformer_blend: float = Field(default=0.0, ge=0.0, le=1.0)
    prerace_elo_weight: float = Field(default=0.0, ge=0.0, le=1.0)
    prerace_use_circuit_ret: bool = True
    hist_grid_win_prior: list[float] | None = None
    hist_grid_pod_prior: list[float] | None = None
    hist_grid_pts_prior: list[float] | None = None
    hist_grid_exp_pos: list[float] | None = None


def apply_win_calibration(
    p_win: np.ndarray,
    *,
    temp: float = 1.0,
    smooth_eps: float = 0.0,
) -> np.ndarray:
    """Apply log-temperature scaling FIRST, then finite-sample Monte Carlo smoothing (sum == 1)."""
    p = np.clip(np.asarray(p_win, dtype=float), 0.0, 1.0)
    n = len(p)
    if n == 0:
        return p
    s = float(np.sum(p))
    p = (p / s) if s > 1e-12 else np.full(n, 1.0 / n, dtype=float)
    if abs(temp - 1.0) > 1e-6:
        log_p = np.log(np.clip(p, 1e-9, 1.0)) / max(temp, 0.2)
        log_p -= float(np.max(log_p))
        ex = np.exp(log_p)
        p = ex / float(np.sum(ex))
    if smooth_eps > 0.0:
        # Apply smoothing AFTER temperature scaling so temp < 1.0 cannot crush the tail floor.
        p = (p + smooth_eps / float(n)) / (1.0 + smooth_eps)
        p = p / float(np.sum(p))
    return p


def apply_binary_temp(p_bin: np.ndarray, *, temp: float = 1.0) -> np.ndarray:
    """Apply temperature scaling in logit space to binary probabilities."""
    p = np.clip(np.asarray(p_bin, dtype=float), 1e-5, 1.0 - 1e-5)
    if abs(temp - 1.0) <= 1e-6:
        return p
    logits = np.log(p / (1.0 - p)) / max(temp, 0.2)
    return np.asarray(1.0 / (1.0 + np.exp(-np.clip(logits, -20.0, 20.0))), dtype=float)


def compute_causal_pit_corrected_win_prior(
    grid: SimInitialGrid,
    *,
    tau_base: float = 8.0,
) -> np.ndarray:
    """Compute a strictly causal pit-corrected track-position win prior over grid.cars."""
    if not grid.cars:
        return np.zeros(0, dtype=float)
    pit_loss = float(grid.pit_lane_loss_s) + max(float(grid.out_lap_penalty_s), 0.0)
    laps_rem = int(grid.total_laps - grid.decision_lap)
    eff_gaps: list[float] = []
    for c in grid.cars:
        needs_stop = (
            c.stops_completed == 0 and not c.used_wet_ever and grid.rainfall == 0 and laps_rem >= 3
        )
        eff_gaps.append(float(c.cum_time_s) + (pit_loss if needs_stop else 0.0))
    arr = np.asarray(eff_gaps, dtype=float)
    arr -= float(np.min(arr))
    rem_frac = max(0.05, float(laps_rem) / float(max(grid.total_laps, 1)))
    tau = max(2.5, float(tau_base) * (0.35 + 1.15 * rem_frac))
    logits = np.clip(-arr / tau, -30.0, 0.0)
    ex = np.exp(logits - float(np.max(logits)))
    return np.asarray(ex / max(float(np.sum(ex)), 1e-12), dtype=float)


@dataclass(frozen=True)
class SimModelBundle:
    """Optional fitted ML bundles wired into coupled 20-car rollouts."""

    pit_policy: PitPolicyBundle | None = None
    overtake: OvertakeModelBundle | None = None
    sc_hazard: SCHazardModelBundle | None = None
    sc_timing: SCTimingModelBundle | None = None
    dnf_hazard: DNFHazardModelBundle | None = None
    sim_cal: SimCalibrationParams | None = None
    ml7_pace: ML7PaceBundle | None = None
    prerace_priors: CircuitPreRacePriors | None = None
    neural_hawkes: NeuralHawkesBundle | None = None


@dataclass(frozen=True)
class SimPerturbation:
    """Knobs for sensitivity decomposition over unobserved assumptions."""

    compound_offset_shift_s: float = 0.0
    sc_hazard_multiplier: float = 1.0
    rival_pit_multiplier: float = 1.0
    stop_std_multiplier: float = 1.0


def _load_causal_quali_gaps(race_dir: Path | None) -> dict[int, float]:
    """Return equal-fuel qualifying gap to field median (seconds) from cached quali laps."""
    if race_dir is None:
        return {}
    qlaps_p = race_dir / "quali_laps.json"
    if not qlaps_p.exists():
        return {}
    best_by_drv: dict[int, float] = {}
    for lp in load_laps_json(qlaps_p):
        if lp.lap_duration is None or lp.is_pit_out_lap or not (55.0 <= lp.lap_duration <= 150.0):
            continue
        prev = best_by_drv.get(lp.driver_number)
        if prev is None or lp.lap_duration < prev:
            best_by_drv[lp.driver_number] = float(lp.lap_duration)
    if len(best_by_drv) < 5:
        return {}
    med = float(np.median(list(best_by_drv.values())))
    return {dn: float(np.clip(t - med, -2.5, 4.0)) for dn, t in best_by_drv.items()}


def build_sim_grid_at_lap(
    race: RaceData,
    priors: PriorParams,
    decision_lap: int,
    *,
    target_driver: int | None = None,
    data_dir: Path | None = None,
    circuit_overtake_rate: float = 0.08,
    circuit_sc_rate: float = 0.03,
    use_practice_priors: bool = True,
    dnf_hazard: DNFHazardModelBundle | None = None,
    ml7_pace: ML7PaceBundle | None = None,
    ml7_pace_blend: float = 0.35,
    sc_timing: SCTimingModelBundle | None = None,
    neural_hawkes: NeuralHawkesBundle | None = None,
) -> SimInitialGrid:
    """Rewind a race strictly causally to decision_lap and emit a validated SimInitialGrid.

    All features, posteriors, penalties, completed pit stops, and car positions are derived
    exclusively from events with event_ts <= cutoff_ts (zero look-ahead leakage).
    """
    lap_map = {(lp.driver_number, lp.lap_number): lp for lp in race.laps}
    if target_driver is not None:
        anchor = lap_map.get((target_driver, decision_lap))
        if anchor is None:
            raise ValueError(
                f"Driver {target_driver} has no lap {decision_lap} "
                f"in {race.spec.year} {race.circuit}"
            )
        cutoff_ts = anchor.finish_ts
    else:
        lap_recs = [lp for lp in race.laps if lp.lap_number == decision_lap]
        if not lap_recs:
            raise ValueError(
                f"No car completed lap {decision_lap} in {race.spec.year} {race.circuit}"
            )
        cutoff_ts = min(lp.finish_ts for lp in lap_recs)

    stream = build_event_stream(race, data_dir)
    m1 = HierarchicalOnlineForecaster(priors, pooling_mode="team_adaptive")
    m1.reset(race.circuit)
    seq_tracker = (
        _StintSeqTracker.for_race(priors, race.circuit, race.total_laps)
        if ml7_pace is not None
        else None
    )
    ml7_obs_by_drv: dict[int, tuple[np.ndarray, np.ndarray, float, float]] = {}
    penalties = CausalPenaltyTracker()

    latest_lap: dict[int, LapRecord] = {}
    last_durs: dict[int, dict[int, float]] = {}
    driver_clean_durs: dict[int, list[float]] = {}
    causal_clean_laps: list[float] = []
    dry_comps_used: dict[int, set[str]] = {}
    used_wet_drivers: set[int] = set()
    start_comp: dict[int, str] = {}
    stops_completed: dict[int, int] = {}
    pit_event_counts: dict[int, int] = {}
    pending_pit: dict[int, tuple[int, str, float]] = {}  # dn -> (pit_lap, compound_after, lane_s)
    last_pit_lap: dict[int, int] = {}
    stuck_laps: dict[int, int] = {}
    st_speeds: dict[int, list[float]] = {}
    counted_pit_stints: set[tuple[int, int]] = set()
    field_dry_pits_total = 0
    field_dry_pits_hard = 0
    field_dry_pits_medium = 0
    track_temp = 30.0
    air_temp = 22.0
    rainfall = 0
    track_status: Literal["GREEN", "SC", "VSC", "RED"] = "GREEN"
    last_neut_end_lap = 0
    prev_sc_count = 0
    race_new_sets: dict[int, dict[str, int]] = {}
    seen_race_stints: set[tuple[int, int]] = set()
    rain_samples = 0
    total_weather_samples = 0
    last_rain_lap = -99

    for ev in stream:
        if ev.event_ts > cutoff_ts:
            break
        penalties.observe(ev)
        if isinstance(ev, WeatherEvent):
            track_temp = float(ev.track_temp)
            air_temp = float(ev.air_temp)
            rainfall = int(ev.rainfall)
            total_weather_samples += 1
            if rainfall > 0:
                rain_samples += 1
                last_rain_lap = max(
                    last_rain_lap, max((lp.lap_number for lp in latest_lap.values()), default=1)
                )
        elif isinstance(ev, RaceControlEvent):
            prev_status = track_status
            next_status = classify_track_status_event(ev.message, ev.flag, prev_status)
            if next_status is not None:
                track_status = next_status
            if prev_status == "GREEN" and track_status in ("SC", "VSC", "RED"):
                prev_sc_count += 1
            if prev_status != "GREEN" and track_status == "GREEN" and ev.lap_number is not None:
                last_neut_end_lap = max(last_neut_end_lap, ev.lap_number)
        elif isinstance(ev, PitEvent):
            pit = ev.pit
            dn = pit.driver_number
            pit_event_counts[dn] = pit_event_counts.get(dn, 0) + 1
            stops_completed[dn] = max(stops_completed.get(dn, 0), pit_event_counts[dn])
            last_pit_lap[dn] = pit.lap_number
            if pit.compound_after in DRY_COMPOUNDS:
                dry_comps_used.setdefault(dn, set()).add(pit.compound_after)
            elif pit.compound_after in WET_COMPOUNDS:
                used_wet_drivers.add(dn)
            pend = pending_pit.get(dn)
            if pend is None or pit.lap_number >= pend[0]:
                pending_pit[dn] = (pit.lap_number, pit.compound_after, float(pit.lane_duration))
        elif isinstance(ev, LapEvent):
            lp = ev.lap
            m1.observe(lp)
            if seq_tracker is not None:
                obs_seq = seq_tracker.observe(lp)
                if obs_seq is not None:
                    ml7_obs_by_drv[lp.driver_number] = (
                        obs_seq[0],
                        obs_seq[1],
                        obs_seq[2],
                        obs_seq[3],
                    )
            dn = lp.driver_number
            if lp.rainfall > 0:
                last_rain_lap = max(last_rain_lap, lp.lap_number)
            latest_lap[dn] = lp
            if (dn, lp.stint_number) not in seen_race_stints:
                seen_race_stints.add((dn, lp.stint_number))
                if lp.compound in DRY_COMPOUNDS and lp.tyre_age <= 1:
                    r_cnts = race_new_sets.setdefault(dn, {"SOFT": 0, "MEDIUM": 0, "HARD": 0})
                    r_cnts[lp.compound] += 1
            last_durs.setdefault(dn, {})[lp.lap_number] = lp.lap_duration
            if lp.is_clean:
                driver_clean_durs.setdefault(dn, []).append(lp.lap_duration)
                causal_clean_laps.append(lp.lap_duration)
            track_temp = float(lp.track_temp)
            rainfall = int(lp.rainfall)
            if dn not in start_comp and lp.stint_number == 1:
                start_comp[dn] = lp.compound
            if lp.compound in DRY_COMPOUNDS:
                dry_comps_used.setdefault(dn, set()).add(lp.compound)
            elif lp.compound in WET_COMPOUNDS:
                used_wet_drivers.add(dn)
            stops_completed[dn] = max(stops_completed.get(dn, 0), max(0, lp.stint_number - 1))
            if lp.is_pit_in:
                last_pit_lap[dn] = lp.lap_number
            pend = pending_pit.get(dn)
            if pend is not None and lp.lap_number > pend[0] and lp.stint_number > 1:
                pending_pit.pop(dn, None)
            if lp.stint_number > 1 and (dn, lp.stint_number) not in counted_pit_stints:
                counted_pit_stints.add((dn, lp.stint_number))
                if lp.compound in DRY_COMPOUNDS:
                    field_dry_pits_total += 1
                    if lp.compound == "HARD":
                        field_dry_pits_hard += 1
                    elif lp.compound == "MEDIUM":
                        field_dry_pits_medium += 1
            if lp.gap_ahead_finish < 1.5 and not lp.is_pit_in and not lp.is_pit_out:
                stuck_laps[dn] = min(stuck_laps.get(dn, 0) + 1, 15)
            else:
                stuck_laps[dn] = 0
            if lp.st_speed is not None and 180.0 <= lp.st_speed <= 380.0:
                st_speeds.setdefault(dn, []).append(float(lp.st_speed))
        else:
            assert_never(ev)

    prac = (
        load_practice_priors(race.spec, data_dir, priors)
        if (use_practice_priors and data_dir is not None)
        else None
    )
    comp_offsets: dict[str, float] = {
        comp: float(
            (
                prac.compound_offset_vs_medium
                if prac is not None
                else priors.compound_pace_offset_vs_medium
            ).get(comp, 0.0)
        )
        for comp in DRY_COMPOUND_CLASSES
    }
    pooled_slope_mean: dict[str, float] = {}
    pooled_slope_std: dict[str, float] = {}
    for comp in DRY_COMPOUND_CLASSES:
        sm, sv = m1._pooled_compound_prior(comp, exclude_key=(-1, -1))
        pooled_slope_mean[comp] = float(np.clip(sm, -0.05, 0.35))
        pooled_slope_std[comp] = float(np.sqrt(max(sv, 1e-6)))

    max_seen_lap = max((lp.lap_number for lp in latest_lap.values()), default=decision_lap)
    active_cars: list[SimCarInitialState] = []
    # Retain active runners within 2 laps of decision_lap (excludes earlier retirements causally).
    min_active_lap = max(1, min(decision_lap, max_seen_lap) - 2)
    fallback_lap_s = (
        float(np.clip(np.median(causal_clean_laps[-40:]), 60.0, 140.0))
        if causal_clean_laps
        else 90.0
    )
    race_dir = resolve_race_dir(race.spec, data_dir) if data_dir is not None else None
    weekend_alloc = compute_weekend_tyre_allocation(race_dir) if use_practice_priors else {}
    quali_gaps = _load_causal_quali_gaps(race_dir) if use_practice_priors else {}
    field_neutral_vals = [v[0] for d in latest_lap if (v := m1.persistent_pace(d)) is not None]
    field_neutral_med = (
        float(np.median(field_neutral_vals))
        if field_neutral_vals
        else fallback_lap_s + priors.fuel_burn_s_per_lap * float(decision_lap)
    )
    wet_comp_samples: dict[str, list[float]] = {c: [] for c in WET_COMPOUNDS}
    for dn, lp_w in latest_lap.items():
        if lp_w.lap_number < min_active_lap or lp_w.compound not in WET_COMPOUNDS:
            continue
        pend_w = pending_pit.get(dn)
        if pend_w is not None and pend_w[0] >= lp_w.lap_number and pend_w[1] != "UNKNOWN":
            continue
        clean_w = driver_clean_durs.get(dn, [])
        sample_dur = float(np.median(clean_w[-5:])) if clean_w else float(lp_w.lap_duration)
        if np.isfinite(sample_dur) and 45.0 <= sample_dur <= 180.0:
            wet_comp_samples[lp_w.compound].append(
                sample_dur + priors.fuel_burn_s_per_lap * float(decision_lap)
            )
    wet_comp_ref: dict[str, float] = {
        c: (
            float(np.median(vals))
            if vals
            else fallback_lap_s + priors.fuel_burn_s_per_lap * float(decision_lap)
        )
        for c, vals in wet_comp_samples.items()
    }

    # Batch-score ML-7 v3 multi-horizon adjustments once at cutoff for all active cars.
    ml7_adj_by_drv: dict[int, tuple[float, float]] = {}  # dn -> (alpha_delta_h5, slope_est)
    if ml7_pace is not None and ml7_obs_by_drv and ml7_pace_blend > 0.0:
        dns_b = sorted(ml7_obs_by_drv)
        seqs_b = np.stack([ml7_obs_by_drv[d][0] for d in dns_b])
        ctxs_b = np.stack([ml7_obs_by_drv[d][1] for d in dns_b])
        mu_b, _ = ml7_pace.predict_batch(seqs_b, ctxs_b)
        for i, d in enumerate(dns_b):
            _, _, m1_h1, m1_h5 = ml7_obs_by_drv[d]
            p1 = m1_h1 + float(mu_b[i, 0])
            p5 = m1_h5 + float(mu_b[i, 2])
            slope_est = ((p5 - p1) / 4.0) + priors.fuel_burn_s_per_lap
            ml7_adj_by_drv[d] = (
                float(np.clip(mu_b[i, 2], -1.8, 1.8)),
                float(np.clip(slope_est, -0.04, 0.25)),
            )

    raw_car_rows: list[tuple[float, int, SimCarInitialState, int, float, float]] = []
    for dn, lp in sorted(latest_lap.items()):
        if lp.lap_number < min_active_lap:
            continue
        persistent = m1.persistent_pace(dn)
        q_gap = quali_gaps.get(dn)
        if q_gap is not None:
            quali_neutral = field_neutral_med + 0.65 * q_gap
            if persistent is not None:
                race_n = len(driver_clean_durs.get(dn, []))
                w_race = min(0.88, race_n / 10.0)
                latent_pace_val = w_race * persistent[0] + (1.0 - w_race) * quali_neutral
            else:
                latent_pace_val = quali_neutral
        elif persistent is not None:
            latent_pace_val = persistent[0]
        else:
            latent_pace_val = fallback_lap_s + priors.fuel_burn_s_per_lap * float(lp.lap_number)
        latent_pace_val = float(np.clip(latent_pace_val, 45.0, 180.0))

        anchor = m1.stint_anchor(dn)
        stint_clean_n = m1.stint_clean_count(dn)
        if anchor is not None:
            alpha_m, beta_m, cov_m = anchor
            alpha_m = float(np.clip(alpha_m, 45.0, 180.0))
            beta_m = float(np.clip(beta_m, -0.15, 0.45))
            alpha_s = float(np.sqrt(max(float(cov_m[0, 0]), 1e-6)))
            beta_s = float(np.sqrt(max(float(cov_m[1, 1]), 1e-6)))
            ab_cov = float(cov_m[0, 1])
        else:
            alpha_m = float(
                np.clip(latent_pace_val + comp_offsets.get(lp.compound, 0.0), 45.0, 180.0)
            )
            beta_m = float(
                pooled_slope_mean.get(
                    lp.compound, priors.global_compound_slope_mean.get(lp.compound, 0.06)
                )
            )
            alpha_s = 0.65
            beta_s = float(pooled_slope_std.get(lp.compound, 0.04))
            ab_cov = 0.0

        # Account for a causal PitEvent already completed before cutoff_ts whose out-lap
        # has not crossed the finish line yet (e.g., NOR L10 pit before PIA L11 line).
        pend = pending_pit.get(dn)
        eff_comp = lp.compound
        eff_stint = lp.stint_number
        pit_in_progress_cost = 0.0
        laps_behind = decision_lap - lp.lap_number
        if pend is not None and pend[0] >= lp.lap_number and pend[1] != "UNKNOWN":
            eff_comp = pend[1]
            eff_stint = max(lp.stint_number, pit_event_counts.get(dn, 0) + 1)
            eff_age = max(0, decision_lap - pend[0] - 1)
            if eff_comp in DRY_COMPOUNDS:
                alpha_m = float(
                    np.clip(latent_pace_val + comp_offsets.get(eff_comp, 0.0), 45.0, 180.0)
                )
            beta_m = float(pooled_slope_mean.get(eff_comp, beta_m))
            beta_s = float(pooled_slope_std.get(eff_comp, beta_s))
            ab_cov = 0.0
            if laps_behind > 0:
                pit_in_progress_cost = pend[2] + max(priors.out_lap_penalty_s, 0.0)
        elif laps_behind <= 0:
            eff_age = int(lp.tyre_age)
        else:
            eff_age = int(lp.tyre_age + laps_behind)

        if eff_comp in DRY_COMPOUNDS and (pend is None or pend[0] < lp.lap_number):
            latent_stint_alpha = latent_pace_val + comp_offsets.get(eff_comp, 0.0)
            w_stint = min(0.75, float(stint_clean_n) / 8.0) if stint_clean_n > 0 else 0.0
            alpha_m = float(w_stint * alpha_m + (1.0 - w_stint) * latent_stint_alpha)
            pooled_b = float(
                pooled_slope_mean.get(
                    eff_comp, priors.global_compound_slope_mean.get(eff_comp, 0.06)
                )
            )
            w_slope = min(1.0, max(0.0, float(stint_clean_n - 3)) / 7.0)
            beta_m = float(w_slope * beta_m + (1.0 - w_slope) * pooled_b)
            if dn in ml7_adj_by_drv and ml7_pace_blend > 0.0 and eff_comp == lp.compound:
                d_alpha_5, ml7_slope = ml7_adj_by_drv[dn]
                alpha_m = float(alpha_m + 0.5 * ml7_pace_blend * d_alpha_5)
                beta_m = float((1.0 - ml7_pace_blend) * beta_m + ml7_pace_blend * ml7_slope)
        elif eff_comp in WET_COMPOUNDS:
            wet_ref = wet_comp_ref.get(
                eff_comp, fallback_lap_s + priors.fuel_burn_s_per_lap * float(decision_lap)
            )
            rel_off = float(np.clip(latent_pace_val - field_neutral_med, -1.5, 1.5))
            w_wet = min(0.55, float(stint_clean_n) / 10.0) if stint_clean_n > 0 else 0.0
            alpha_m = float(
                np.clip(
                    w_wet * alpha_m + (1.0 - w_wet) * (wet_ref + rel_off),
                    wet_ref - 3.5,
                    wet_ref + 3.5,
                )
            )
            beta_m = float(np.clip(beta_m, -0.04, 0.08))
            alpha_s = max(alpha_s, 0.70)

        if eff_comp in WET_COMPOUNDS or rainfall > 0:
            alpha_s = max(alpha_s, 0.65)

        if eff_comp in DRY_COMPOUNDS and causal_clean_laps:
            ref_alpha = fallback_lap_s + priors.fuel_burn_s_per_lap * float(decision_lap)
            alpha_m = float(ref_alpha + 0.75 * (alpha_m - ref_alpha))
            tol_s = 2.4 if rainfall == 0 else 4.0
            alpha_lo = max(45.0, ref_alpha - tol_s)
            alpha_hi = min(180.0, ref_alpha + tol_s)
            alpha_m = float(np.clip(alpha_m, alpha_lo, alpha_hi))
            latent_pace_val = float(np.clip(latent_pace_val, alpha_lo, alpha_hi))

        if laps_behind <= 0:
            cum_t = float(lp.finish_ts - cutoff_ts)
        else:
            est_lap_dur = float(
                np.clip(
                    alpha_m
                    + beta_m * float(lp.tyre_age + 1)
                    - priors.fuel_burn_s_per_lap * float(decision_lap),
                    60.0,
                    150.0,
                )
            )
            cum_t = float(
                lp.finish_ts + laps_behind * est_lap_dur + pit_in_progress_cost - cutoff_ts
            )
            # Car has not yet crossed decision_lap by cutoff_ts, so keep it strictly behind 0.0.
            if cum_t < 0.05:
                cum_t = 0.05 + 0.02 * float(laps_behind)

        d_map = last_durs.get(dn, {})
        p3 = d_map.get(lp.lap_number - 3)
        pace_drop_3 = (
            float(np.clip(lp.lap_duration - p3, -4.0, 6.0))
            if p3 is not None and lp.stint_lap >= 4
            else 0.0
        )
        used = dry_comps_used.get(dn, set())
        spd_hist = st_speeds.get(dn)
        st_kph = (
            float(np.mean(spd_hist[-5:]))
            if spd_hist is not None and len(spd_hist) > 0
            else DEFAULT_ST_SPEED_KPH
        )
        alloc_pre = weekend_alloc.get(dn, {"SOFT": 2, "MEDIUM": 2, "HARD": 2})
        r_used = race_new_sets.get(dn, {"SOFT": 0, "MEDIUM": 0, "HARD": 0})
        rem_soft = max(0, min(8, alloc_pre.get("SOFT", 2) - r_used.get("SOFT", 0)))
        rem_med = max(0, min(4, alloc_pre.get("MEDIUM", 2) - r_used.get("MEDIUM", 0)))
        rem_hard = max(0, min(2, alloc_pre.get("HARD", 2) - r_used.get("HARD", 0)))
        dnf_rate = (
            dnf_hazard.predict_car_dnf_per_lap(
                circuit=race.circuit,
                team_name=lp.team_name,
                lap=decision_lap,
                total_laps=race.total_laps,
                rainfall=rainfall,
            )
            if dnf_hazard is not None
            else 0.0
        )

        car_obj = SimCarInitialState(
            driver_number=dn,
            driver_code=lp.driver_code,
            team_name=lp.team_name,
            lap_number=decision_lap,
            cum_time_s=cum_t,
            compound=eff_comp,
            tyre_age=eff_age,
            stint_number=eff_stint,
            stops_completed=stops_completed.get(dn, 0),
            used_soft="SOFT" in used,
            used_medium="MEDIUM" in used,
            used_hard="HARD" in used,
            used_wet_ever=dn in used_wet_drivers,
            start_compound=start_comp.get(dn, lp.compound),
            alpha_mean=alpha_m if math.isfinite(alpha_m) else fallback_lap_s,
            alpha_std=alpha_s,
            beta_mean=beta_m,
            beta_std=beta_s,
            alpha_beta_cov=ab_cov,
            unserved_penalty_s=penalties.unserved_seconds(dn),
            has_unserved_drive_through=penalties.has_unserved_drive_through(dn),
            st_speed_kph=st_kph,
            pace_drop_last_3=pace_drop_3,
            stuck_in_traffic_laps=stuck_laps.get(dn, 0),
            last_pit_lap=last_pit_lap.get(dn, -99),
            latent_pace_s=latent_pace_val,
            dnf_rate_per_lap=dnf_rate,
            rem_new_soft=rem_soft,
            rem_new_medium=rem_med,
            rem_new_hard=rem_hard,
        )
        pooled_c = float(
            pooled_slope_mean.get(eff_comp, priors.global_compound_slope_mean.get(eff_comp, 0.06))
        )
        raw_car_rows.append((cum_t, dn, car_obj, stint_clean_n, pace_drop_3, pooled_c))

    raw_car_rows.sort(key=lambda r: (r[0], r[1]))
    # Compute causal wetness state (0=DRY, 1=DAMP_CROSSOVER, 2=WET) across active cars.
    n_wet_cars = sum(1 for _, _, co, _, _, _ in raw_car_rows if co.compound in WET_COMPOUNDS)
    wet_car_frac = float(n_wet_cars / max(len(raw_car_rows), 1))
    if rainfall > 0 or wet_car_frac >= 0.70:
        wetness_state = 2
    elif wet_car_frac >= 0.08 or (rain_samples > 0 and max_seen_lap - last_rain_lap <= 4):
        wetness_state = 1
    else:
        wetness_state = 0

    # Pace-management guard: leaders running in clean air (>=2.0s buffer ahead of P+1) on dry
    # tyres without an active tyre cliff should not have inflated degradation slopes.
    active_cars = []
    for pos_idx, (_, _, co, s_clean_n, p_drop3, pooled_c) in enumerate(raw_car_rows):
        upd: dict[str, object] = {}
        if wetness_state == 1 and co.alpha_std < 0.85:
            upd["alpha_std"] = 0.85
        gap_behind = (
            raw_car_rows[pos_idx + 1][0] - co.cum_time_s
            if pos_idx + 1 < len(raw_car_rows)
            else 15.0
        )
        if (
            pos_idx < 5
            and gap_behind >= 2.0
            and co.compound in DRY_COMPOUNDS
            and s_clean_n >= 4
            and p_drop3 < 0.55
        ):
            capped_b = float(np.clip(co.beta_mean, -0.02, pooled_c + 0.032))
            if abs(capped_b - co.beta_mean) > 1e-6:
                upd["beta_mean"] = capped_b
        active_cars.append(co.model_copy(update=upd) if upd else co)

    viable_dry = (
        dnf_hazard.viable_laps_for_circuit(race.circuit)
        if dnf_hazard is not None
        else [22.0, 32.0, 42.0]
    )
    wet_mat = (
        dnf_hazard.wet_trans_matrix
        if dnf_hazard is not None
        else [
            [0.996, 0.003, 0.001],
            [0.140, 0.780, 0.080],
            [0.015, 0.095, 0.890],
        ]
    )
    pit_lane_loss = float(
        priors.pit_lane_median_by_circuit.get(race.circuit, priors.pit_lane_global_median)
    )
    field_hard_share = (
        float(field_dry_pits_hard / field_dry_pits_total)
        if field_dry_pits_total > 0
        else DEFAULT_FIELD_HARD_PIT_SHARE
    )
    field_medium_share = (
        float(field_dry_pits_medium / field_dry_pits_total)
        if field_dry_pits_total > 0
        else DEFAULT_FIELD_MEDIUM_PIT_SHARE
    )
    rain_frac = float(rain_samples / total_weather_samples) if total_weather_samples > 0 else 0.0
    rain_trans = (
        max(0.025, dnf_hazard.weather_dry_to_rain_rate if dnf_hazard is not None else 0.0)
        if rain_frac > 0.05
        else (
            dnf_hazard.weather_dry_to_rain_rate
            if (dnf_hazard is not None and rainfall == 0 and (track_temp - air_temp) <= 4.0)
            else (0.012 if (rainfall == 0 and (track_temp - air_temp) <= 4.0) else 0.0)
        )
    )
    dry_trans = (
        dnf_hazard.weather_rain_to_dry_rate
        if (dnf_hazard is not None and rainfall > 0)
        else (0.025 if rainfall > 0 else 0.03)
    )
    laps_since_sc_val = (
        max(0, decision_lap - max(last_neut_end_lap, 1)) if prev_sc_count > 0 else None
    )
    eff_nh = neural_hawkes
    if eff_nh is None and sc_timing is not None:
        eff_nh = NeuralHawkesBundle.load()
    nh_hazards = (
        eff_nh.forecast_future_hazards(
            sc_timing,
            circuit=race.circuit,
            current_lap=decision_lap,
            total_laps=race.total_laps,
            rainfall=1 if rainfall > 0 else 0,
            prev_sc_count=prev_sc_count,
            laps_since_last_sc=laps_since_sc_val,
        )
        if (sc_timing is not None and eff_nh is not None)
        else []
    )
    return SimInitialGrid(
        session_key=race.spec.session_key,
        year=race.spec.year,
        circuit=race.circuit,
        decision_lap=decision_lap,
        total_laps=race.total_laps,
        track_temp=float(np.clip(track_temp, -20.0, 90.0)),
        rainfall=1 if rainfall > 0 else 0,
        is_neutralized_now=track_status != "GREEN",
        laps_since_neutralized=max(0, decision_lap - last_neut_end_lap),
        circuit_overtake_rate=float(np.clip(circuit_overtake_rate, 0.0, 1.0)),
        circuit_sc_rate=float(np.clip(circuit_sc_rate, 0.0, 1.0)),
        pit_lane_loss_s=float(np.clip(pit_lane_loss, 10.0, 45.0)),
        out_lap_penalty_s=float(np.clip(priors.out_lap_penalty_s, -1.0, 12.0)),
        pit_stop_std_s=float(np.clip(priors.pit_stop_std, 0.1, 5.0)),
        out_lap_penalty_std_s=float(np.clip(priors.out_lap_penalty_std, 0.1, 5.0)),
        fuel_burn_s_per_lap=float(np.clip(priors.fuel_burn_s_per_lap, 0.0, 0.25)),
        obs_std_s=float(np.sqrt(max(priors.obs_var, 0.01))),
        sc_base_per_lap=float(
            np.clip(priors.sc_hazard_per_lap + priors.vsc_hazard_per_lap, 0.0, 0.3)
        ),
        wet_to_dry_pace_gain_s=float(np.clip(priors.wet_to_dry_pace_gain_s, -6.5, -1.5)),
        field_hard_pit_share=field_hard_share,
        field_medium_pit_share=field_medium_share,
        compound_offset_vs_medium=comp_offsets,
        pooled_compound_slope_mean=pooled_slope_mean,
        pooled_compound_slope_std=pooled_slope_std,
        prev_sc_count=prev_sc_count,
        laps_since_sc=laps_since_sc_val,
        rain_transition_prob=rain_trans,
        dry_transition_prob=dry_trans,
        viable_laps_dry=viable_dry,
        wetness_state=wetness_state,
        wet_trans_matrix=wet_mat,
        neural_sc_lap_hazards=nh_hazards,
        cars=active_cars,
    )
