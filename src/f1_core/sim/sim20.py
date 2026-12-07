"""Vectorized coupled 20-car Monte Carlo counterfactual race simulator.

Combines strictly causal M1-v2 team-clustered pace posteriors, calibrated ML-2 rival
pit-trigger and dry compound policies, ML-3 overtaking and blocked-lap traffic delay,
regularized ML-4 SC/VSC hazard, and FIA race-control penalty tracking.
"""

from __future__ import annotations

import math
import time
from dataclasses import dataclass
from typing import Literal

import numpy as np
from threadpoolctl import threadpool_limits

from f1_core.models.overtake import OvertakeModelBundle
from f1_core.models.pit_policy import (
    DRY_COMPOUND_CLASSES,
    TWO_COMPOUND_FINAL_STOP_LAPS,
    DryCompound,
    PitPolicyBundle,
)
from f1_core.sim.grid import (
    JointStrategyOption,
    PitWindowRegretCurve,
    SensitivityEntry,
    SimCalibrationParams,
    SimCarInitialState,
    SimInitialGrid,
    SimModelBundle,
    SimPerturbation,
    SimRolloutSummary,
    TargetPitAction,
    build_sim_grid_at_lap,
    compound_code,
)

__all__ = [
    "FIA_POINTS_TABLE",
    "JointStrategyOption",
    "PitWindowRegretCurve",
    "SensitivityEntry",
    "SimCarInitialState",
    "SimInitialGrid",
    "SimModelBundle",
    "SimPerturbation",
    "SimRolloutSummary",
    "TargetPitAction",
    "build_sim_grid_at_lap",
    "simulate_20car_rollouts",
    "simulate_undercut_pair_probability",
    "sweep_joint_strategy_grid",
    "sweep_pit_window_regret",
]

FIA_POINTS_TABLE: tuple[float, ...] = (25.0, 18.0, 15.0, 12.0, 10.0, 8.0, 6.0, 4.0, 2.0, 1.0)
_SC_PACE_ADD_S = 35.0
_VSC_PACE_ADD_S = 24.0
_SC_PIT_DISCOUNT = 0.58
_MIN_BLOCKED_GAP_S = 0.35
_DRIVE_THROUGH_UNSERVED_PENALTY_S = 20.0
_FIA_TWO_COMPOUND_PENALTY_S = 30.0


@dataclass(frozen=True)
class _CRNWorkspace:
    """Pre-sampled common random numbers shared across candidate counterfactual pit actions."""

    alpha_draws: np.ndarray  # (N, C)
    alpha_fresh_draws: np.ndarray  # (N, C)
    beta_init_draws: np.ndarray  # (N, C)
    beta_new_draws: np.ndarray  # (N, C, 3) for SOFT/MEDIUM/HARD
    lap_noise: np.ndarray  # (N, L, C)
    pit_noise: np.ndarray  # (N, L, C)
    out_lap_noise: np.ndarray  # (N, L, C)
    u_pit: np.ndarray  # (N, L, C)
    u_comp: np.ndarray  # (N, L, C)
    u_pass: np.ndarray  # (N, L, C)
    u_sc: np.ndarray  # (N, L)
    u_sc_kind: np.ndarray  # (N, L)
    u_sc_dur: np.ndarray  # (N, L)
    u_dnf: np.ndarray  # (N, L, C)
    u_weather: np.ndarray  # (N, L)


def _viable_laps_vec(comp_codes: np.ndarray) -> np.ndarray:
    return np.where(
        comp_codes == 0,
        22.0,
        np.where(comp_codes == 1, 32.0, np.where(comp_codes == 2, 42.0, 26.0)),
    )


def _shift_binary_probs(probs: np.ndarray, logit_shift: float) -> np.ndarray:
    if abs(logit_shift) < 1e-9:
        return np.clip(probs, 0.0, 1.0)
    pc = np.clip(probs, 1e-6, 1.0 - 1e-6)
    z = np.log(pc / (1.0 - pc)) + logit_shift
    return np.asarray(1.0 / (1.0 + np.exp(-np.clip(z, -30.0, 30.0))), dtype=float)


def _predict_batched_pit_proba(bundle: PitPolicyBundle, x_mat: np.ndarray) -> np.ndarray:
    """Predict next-lap pit probabilities matching calibrated PM2."""
    n = len(x_mat)
    if n == 0:
        return np.empty(0, dtype=float)
    probs = bundle.predict_pit_proba_full(x_mat)
    return np.asarray(probs, dtype=float)


def _predict_batched_overtake(
    bundle: OvertakeModelBundle, x_mat: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    """Batch-predict (calibrated pass_prob, traffic_delay_s) cleanly over battle pairs."""
    n = len(x_mat)
    if n == 0:
        return np.empty(0, dtype=float), np.empty(0, dtype=float)
    p_pass = bundle.predict_pass_proba_ml(x_mat)
    delay = np.clip(bundle.predict_delay_baseline(x_mat), 0.0, 2.5)
    return p_pass, np.asarray(delay, dtype=float)


def _sample_crn_workspace(
    grid: SimInitialGrid,
    n_rollouts: int,
    n_laps: int,
    seed: int,
    perturbation: SimPerturbation,
    sim_cal: SimCalibrationParams | None = None,
) -> _CRNWorkspace:
    cal = sim_cal if sim_cal is not None else SimCalibrationParams()
    rng = np.random.default_rng(seed)
    n_cars = len(grid.cars)
    a_scale = float(np.clip(cal.alpha_std_scale, 0.1, 5.0))
    b_scale = float(np.clip(cal.beta_std_scale, 0.1, 5.0))

    alpha_draws = np.empty((n_rollouts, n_cars), dtype=float)
    beta_init_draws = np.empty((n_rollouts, n_cars), dtype=float)
    car_resids = np.empty((n_rollouts, n_cars), dtype=float)
    fresh_means = np.empty(n_cars, dtype=float)
    fresh_sds = np.empty(n_cars, dtype=float)
    is_dry_init = np.empty(n_cars, dtype=bool)
    for c_idx, car in enumerate(grid.cars):
        eff_as = car.alpha_std * a_scale
        eff_bs = car.beta_std * b_scale
        var_a = max(eff_as**2, 1e-6)
        var_b = max(eff_bs**2, 1e-6)
        max_cov = 0.95 * math.sqrt(var_a * var_b)
        cov_ab = float(np.clip(car.alpha_beta_cov * a_scale * b_scale, -max_cov, max_cov))
        cov_mat = np.array([[var_a, cov_ab], [cov_ab, var_b]], dtype=float)
        draws = rng.multivariate_normal(
            np.array([car.alpha_mean, car.beta_mean], dtype=float),
            cov_mat,
            size=n_rollouts,
        )
        alpha_draws[:, c_idx] = draws[:, 0]
        beta_init_draws[:, c_idx] = np.clip(draws[:, 1], -0.15, 0.35)

        age0 = float(car.tyre_age)
        dry_car = compound_code(car.compound) < 3
        is_dry_init[c_idx] = dry_car
        pooled_init = grid.pooled_compound_slope_mean.get(car.compound, 0.06)
        if dry_car and car.latent_pace_s is not None and car.latent_pace_s > 40.0:
            comp_off = float(grid.compound_offset_vs_medium.get(car.compound, 0.0))
            fresh_means[c_idx] = car.latent_pace_s + comp_off
        else:
            fresh_means[c_idx] = (car.alpha_mean + car.beta_mean * age0) - pooled_init * age0
        pace_now_var = var_a + (age0**2) * var_b + 2.0 * age0 * cov_ab
        fresh_sds[c_idx] = min(math.sqrt(max(pace_now_var, 1e-4)), 0.12)
        car_resids[:, c_idx] = (alpha_draws[:, c_idx] - car.alpha_mean) + (
            beta_init_draws[:, c_idx] - car.beta_mean
        ) * age0

    corr = 0.7
    ortho_scale = math.sqrt(1.0 - corr * corr)
    fresh_noise = rng.normal(0.0, 1.0, size=(n_rollouts, n_cars))
    fresh_sample = (
        fresh_means[None, :] + corr * car_resids + ortho_scale * fresh_sds[None, :] * fresh_noise
    )
    alpha_fresh_draws = np.where(is_dry_init[None, :], fresh_sample, alpha_draws)

    beta_new_draws = np.empty((n_rollouts, n_cars, 3), dtype=float)
    between_car_sd = 0.012
    for comp_idx, comp in enumerate(DRY_COMPOUND_CLASSES):
        sm = grid.pooled_compound_slope_mean.get(comp, 0.06)
        total_var = grid.pooled_compound_slope_std.get(comp, 0.03) ** 2
        car_var = min(between_car_sd**2, 0.35 * total_var)
        shared_sd = math.sqrt(max(total_var - car_var, 1e-6))
        car_sd = math.sqrt(max(car_var, 1e-6))
        # Decompose unseen compound slope uncertainty into shared track factor + car residual
        # matching the hierarchical M1-v2 generative model.
        shared_draw = rng.normal(sm, shared_sd, size=(n_rollouts, 1))
        car_resid = rng.normal(0.0, car_sd, size=(n_rollouts, n_cars))
        beta_new_draws[:, :, comp_idx] = np.clip(shared_draw + car_resid, -0.05, 0.35)

    lap_sd = grid.obs_std_s * float(np.clip(cal.lap_noise_scale, 0.1, 5.0))
    pit_sd = grid.pit_stop_std_s * perturbation.stop_std_multiplier
    out_sd = grid.out_lap_penalty_std_s * perturbation.stop_std_multiplier
    return _CRNWorkspace(
        alpha_draws=alpha_draws,
        alpha_fresh_draws=alpha_fresh_draws,
        beta_init_draws=beta_init_draws,
        beta_new_draws=beta_new_draws,
        lap_noise=rng.normal(0.0, lap_sd, size=(n_rollouts, n_laps, n_cars)),
        pit_noise=rng.normal(0.0, pit_sd, size=(n_rollouts, n_laps, n_cars)),
        out_lap_noise=rng.normal(0.0, out_sd, size=(n_rollouts, n_laps, n_cars)),
        u_pit=rng.random((n_rollouts, n_laps, n_cars), dtype=np.float32),
        u_comp=rng.random((n_rollouts, n_laps, n_cars), dtype=np.float32),
        u_pass=rng.random((n_rollouts, n_laps, n_cars), dtype=np.float32),
        u_sc=rng.random((n_rollouts, n_laps), dtype=np.float32),
        u_sc_kind=rng.random((n_rollouts, n_laps), dtype=np.float32),
        u_sc_dur=rng.random((n_rollouts, n_laps), dtype=np.float32),
        u_dnf=rng.random((n_rollouts, n_laps, n_cars), dtype=np.float32),
        u_weather=rng.random((n_rollouts, n_laps), dtype=np.float32),
    )


def _sc_per_lap_hazard_vec(
    grid: SimInitialGrid,
    models: SimModelBundle,
    lap_num: int,
    perturbation: SimPerturbation,
    rainfall_now: np.ndarray,
    prev_sc_cnt: np.ndarray,
    last_sc_lap: np.ndarray,
    pack_tightness: np.ndarray,
) -> np.ndarray:
    """Compute per-rollout per-lap SC/VSC hazard using SC-HAWKES v2 or SCB1."""
    n = len(rainfall_now)
    if perturbation.sc_hazard_multiplier <= 0.0:
        return np.zeros(n, dtype=float)
    if models.sc_timing is not None:
        sct = models.sc_timing
        c_rate = sct.circuit_sc_rates.get(grid.circuit, sct.global_lap_rate)
        lap_frac = float(np.clip(lap_num / float(max(grid.total_laps, 1)), 0.0, 1.0))
        is_lap1 = 1.0 if lap_num == 1 else 0.0
        is_lap23 = 1.0 if lap_num in (2, 3) else 0.0
        is_late = 1.0 if lap_frac >= 0.65 else 0.0
        dt = np.maximum(lap_num - last_sc_lap, 1).astype(float)
        excite = np.where(
            (prev_sc_cnt > 0) & (last_sc_lap > 0) & (dt <= 8.0),
            np.exp(-dt / max(sct.restart_decay_tau, 0.5)),
            0.0,
        )
        x_mat = np.column_stack(
            [
                np.full(n, is_lap1),
                np.full(n, is_lap23),
                np.full(n, lap_frac),
                np.full(n, is_late),
                np.full(n, float(np.clip(c_rate, 0.0, 0.25))),
                (rainfall_now > 0).astype(float),
                np.minimum(prev_sc_cnt, 3).astype(float),
                excite,
                np.clip(pack_tightness, 0.0, 1.0),
            ]
        )
        k_use = min(len(sct.coef), x_mat.shape[1])
        mean_a = np.asarray(sct.scaler_mean[:k_use], dtype=float)
        scale_a = np.maximum(np.asarray(sct.scaler_scale[:k_use], dtype=float), 1e-12)
        coef_a = np.asarray(sct.coef[:k_use], dtype=float)
        z = sct.intercept + ((x_mat[:, :k_use] - mean_a) / scale_a) @ coef_a
        base = np.clip(1.0 / (1.0 + np.exp(-np.clip(z, -20.0, 20.0))), 0.001, 0.65)
        return np.asarray(np.clip(base * perturbation.sc_hazard_multiplier, 0.0, 0.65), dtype=float)
    if models.sc_hazard is not None:
        is_open = 1.0 if lap_num <= 3 else 0.0
        x_base = np.column_stack(
            [
                np.full(n, grid.circuit_sc_rate),
                np.full(n, is_open),
                (rainfall_now > 0).astype(float),
            ]
        )
        prob_h = np.clip(models.sc_hazard.baseline_logistic.predict_proba(x_base)[:, 1], 0.0, 1.0)
        h_val = max(models.sc_hazard.horizon, 1)
        base = 1.0 - np.power(1.0 - prob_h, 1.0 / float(h_val))
        return np.asarray(np.clip(base * perturbation.sc_hazard_multiplier, 0.0, 0.4), dtype=float)
    return np.full(
        n, float(np.clip(grid.sc_base_per_lap * perturbation.sc_hazard_multiplier, 0.0, 0.4))
    )


def _fallback_rival_pit_prob(
    tyre_age: np.ndarray,
    comp_code: np.ndarray,
    used_two: np.ndarray,
    laps_rem: float,
    is_neut: np.ndarray,
) -> np.ndarray:
    """Simple parametric pit-trigger hazard used only when PitPolicyBundle is omitted."""
    age_center = np.where(comp_code == 0, 16.0, np.where(comp_code == 1, 23.0, 32.0))
    z = -4.2 + 0.16 * (tyre_age - age_center) + 1.1 * (1.0 - used_two) * (laps_rem <= 20.0)
    z = z + 0.8 * is_neut * (tyre_age >= 8.0)
    return np.asarray(1.0 / (1.0 + np.exp(-np.clip(z, -20.0, 20.0))), dtype=float)


def _fallback_overtake(
    gap_start: np.ndarray,
    pace_delta: np.ndarray,
    tyre_age_delta: np.ndarray,
    circuit_rate: float,
    in_drs_train: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Simple physics-anchored overtake & traffic delay used when OvertakeModelBundle is omitted."""
    base_logit = math.log(max(circuit_rate, 1e-3) / max(1.0 - circuit_rate, 1e-3))
    z = (
        base_logit
        - 1.3 * (gap_start - 0.8)
        + 1.6 * pace_delta
        + 0.04 * tyre_age_delta
        - 0.65 * in_drs_train
    )
    p_pass = np.asarray(1.0 / (1.0 + np.exp(-np.clip(z, -20.0, 20.0))), dtype=float)
    delay = np.asarray(np.clip(0.25 + 0.45 * np.maximum(pace_delta, 0.0), 0.05, 1.8), dtype=float)
    return p_pass, delay


def _run_coupled_rollouts_raw(
    grid: SimInitialGrid,
    forced_actions: dict[int, tuple[int | None, DryCompound | None]],
    target_driver: int,
    models: SimModelBundle,
    crn: _CRNWorkspace,
    horizon_end_lap: int,
    perturbation: SimPerturbation,
    allow_subsequent_stops: bool = True,
    second_forced_stop: tuple[int, DryCompound] | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Run vectorized (N, C) coupled rollouts; return ranks, final_time, traffic, sc, cover."""
    n_rollouts, n_cars = crn.alpha_draws.shape
    n_laps = horizon_end_lap - grid.decision_lap

    dn_to_idx = {car.driver_number: idx for idx, car in enumerate(grid.cars)}
    if target_driver not in dn_to_idx:
        raise ValueError(f"Target driver {target_driver} is not in SimInitialGrid")
    target_idx = dn_to_idx[target_driver]

    forced_pit_lap = np.full(n_cars, -1, dtype=int)
    forced_next_comp = np.full(n_cars, -1, dtype=int)
    is_forced_car = np.zeros(n_cars, dtype=bool)
    for dn, (plap, ncomp) in forced_actions.items():
        if dn not in dn_to_idx:
            continue
        c_i = dn_to_idx[dn]
        is_forced_car[c_i] = True
        if plap is not None:
            forced_pit_lap[c_i] = plap
            forced_next_comp[c_i] = compound_code(ncomp) if ncomp is not None else 2

    team_ids_map: dict[str, int] = {}
    team_id = np.empty(n_cars, dtype=int)
    st_speed = np.empty(n_cars, dtype=float)
    start_comp_code = np.empty(n_cars, dtype=int)
    pace_drop_init = np.empty(n_cars, dtype=float)
    comp_off_arr = np.array(
        [
            grid.compound_offset_vs_medium.get("SOFT", -0.35),
            grid.compound_offset_vs_medium.get("MEDIUM", 0.0),
            grid.compound_offset_vs_medium.get("HARD", 0.35),
            0.0,
            0.0,
        ],
        dtype=float,
    )
    comp_off_shifted = comp_off_arr.copy()
    comp_off_shifted[:3] += perturbation.compound_offset_shift_s

    for c_i, car in enumerate(grid.cars):
        if car.team_name not in team_ids_map:
            team_ids_map[car.team_name] = len(team_ids_map)
        team_id[c_i] = team_ids_map[car.team_name]
        st_speed[c_i] = car.st_speed_kph
        start_comp_code[c_i] = compound_code(car.start_compound)
        pace_drop_init[c_i] = car.pace_drop_last_3

    cum_time = np.broadcast_to(
        np.array([c.cum_time_s for c in grid.cars], dtype=float), (n_rollouts, n_cars)
    ).copy()
    comp_code = np.broadcast_to(
        np.array([compound_code(c.compound) for c in grid.cars], dtype=int), (n_rollouts, n_cars)
    ).copy()
    init_comp_code = comp_code.copy()

    tyre_age = np.broadcast_to(
        np.array([c.tyre_age for c in grid.cars], dtype=float), (n_rollouts, n_cars)
    ).copy()
    init_age = tyre_age.copy()
    stint_num = np.broadcast_to(
        np.array([c.stint_number for c in grid.cars], dtype=float), (n_rollouts, n_cars)
    ).copy()
    stint_lap = np.maximum(tyre_age + 1.0, 1.0)
    used_soft = np.broadcast_to(
        np.array([c.used_soft for c in grid.cars], dtype=bool), (n_rollouts, n_cars)
    ).copy()
    used_med = np.broadcast_to(
        np.array([c.used_medium for c in grid.cars], dtype=bool), (n_rollouts, n_cars)
    ).copy()
    used_hard = np.broadcast_to(
        np.array([c.used_hard for c in grid.cars], dtype=bool), (n_rollouts, n_cars)
    ).copy()
    used_wet = np.broadcast_to(
        np.array(
            [c.used_wet_ever or compound_code(c.compound) >= 3 for c in grid.cars], dtype=bool
        ),
        (n_rollouts, n_cars),
    ).copy()
    last_pit = np.broadcast_to(
        np.array([c.last_pit_lap for c in grid.cars], dtype=int), (n_rollouts, n_cars)
    ).copy()
    is_dnf = np.zeros((n_rollouts, n_cars), dtype=bool)
    init_dnf_rate = np.array([c.dnf_rate_per_lap for c in grid.cars], dtype=float)
    rem_soft = np.broadcast_to(
        np.array([c.rem_new_soft for c in grid.cars], dtype=int), (n_rollouts, n_cars)
    ).copy()
    rem_med = np.broadcast_to(
        np.array([c.rem_new_medium for c in grid.cars], dtype=int), (n_rollouts, n_cars)
    ).copy()
    rem_hard = np.broadcast_to(
        np.array([c.rem_new_hard for c in grid.cars], dtype=int), (n_rollouts, n_cars)
    ).copy()
    sim_cal = models.sim_cal if models.sim_cal is not None else SimCalibrationParams()
    heavy_rain_init = (grid.rainfall > 0) and (
        bool(np.any(init_comp_code >= 3))
        or (n_cars > 0 and (sum(1 for c in grid.cars if c.used_wet_ever) * 3) >= n_cars)
    )
    unserved_pen = np.broadcast_to(
        np.array([c.unserved_penalty_s for c in grid.cars], dtype=float), (n_rollouts, n_cars)
    ).copy()
    unserved_dt = np.broadcast_to(
        np.array([c.has_unserved_drive_through for c in grid.cars], dtype=bool),
        (n_rollouts, n_cars),
    ).copy()
    stuck_cnt = np.broadcast_to(
        np.array([c.stuck_in_traffic_laps for c in grid.cars], dtype=float), (n_rollouts, n_cars)
    ).copy()
    has_pitted_ever = stint_num > 1.5

    alpha_fresh = crn.alpha_fresh_draws.copy()
    init_comp_off = comp_off_arr[init_comp_code]

    alpha_curr = crn.alpha_draws.copy()
    beta_curr = crn.beta_init_draws.copy()
    just_pitted_prev = np.zeros((n_rollouts, n_cars), dtype=bool)

    init_ord0 = np.argsort(cum_time[0])
    init_sorted0 = cum_time[0][init_ord0]
    init_inv0 = np.empty(n_cars, dtype=int)
    init_inv0[init_ord0] = np.arange(n_cars)
    init_gap_s0 = np.full(n_cars, 30.0, dtype=float)
    init_gap_s0[1:] = np.clip(init_sorted0[1:] - init_sorted0[:-1], 0.0, 30.0)
    prev_gap_ahead = np.broadcast_to(init_gap_s0[init_inv0], (n_rollouts, n_cars)).copy()
    prev_order = np.broadcast_to(init_ord0, (n_rollouts, n_cars)).copy()
    prev_sorted_t = np.broadcast_to(init_sorted0, (n_rollouts, n_cars)).copy()
    pace_drop_roll = np.broadcast_to(pace_drop_init, (n_rollouts, n_cars)).copy()

    neut_rem = np.full(n_rollouts, 2 if grid.is_neutralized_now else 0, dtype=int)
    neut_kind = np.full(n_rollouts, 2 if grid.is_neutralized_now else 0, dtype=int)

    target_traffic_delay = np.zeros(n_rollouts, dtype=float)
    target_sc_pit_discount = np.zeros(n_rollouts, dtype=bool)
    rival_covered_target = np.zeros(n_rollouts, dtype=bool)
    target_forced_lap = int(forced_pit_lap[target_idx])

    row_arange = np.arange(n_rollouts)[:, None]
    dry_mask_base = np.ones((n_rollouts, n_cars), dtype=bool)
    lim = 1 if n_rollouts <= 100 else None
    thread_ctx = threadpool_limits(limits=lim, user_api="openmp")
    thread_ctx.__enter__()
    try:
        return _run_coupled_rollouts_loop(
            grid=grid,
            n_rollouts=n_rollouts,
            n_cars=n_cars,
            n_laps=n_laps,
            target_idx=target_idx,
            forced_pit_lap=forced_pit_lap,
            forced_next_comp=forced_next_comp,
            is_forced_car=is_forced_car,
            models=models,
            crn=crn,
            perturbation=perturbation,
            allow_subsequent_stops=allow_subsequent_stops,
            second_forced_stop=second_forced_stop,
            team_id=team_id,
            start_comp_code=start_comp_code,
            st_speed=st_speed,
            pace_drop_roll=pace_drop_roll,
            comp_off_arr=comp_off_arr,
            comp_off_shifted=comp_off_shifted,
            cum_time=cum_time,
            comp_code=comp_code,
            tyre_age=tyre_age,
            init_age=init_age,
            stint_num=stint_num,
            stint_lap=stint_lap,
            used_soft=used_soft,
            used_med=used_med,
            used_hard=used_hard,
            used_wet=used_wet,
            last_pit=last_pit,
            unserved_pen=unserved_pen,
            unserved_dt=unserved_dt,
            stuck_cnt=stuck_cnt,
            has_pitted_ever=has_pitted_ever,
            alpha_fresh=alpha_fresh,
            init_comp_off=init_comp_off,
            alpha_curr=alpha_curr,
            beta_curr=beta_curr,
            just_pitted_prev=just_pitted_prev,
            prev_gap_ahead=prev_gap_ahead,
            prev_order=prev_order,
            prev_sorted_t=prev_sorted_t,
            neut_rem=neut_rem,
            neut_kind=neut_kind,
            target_traffic_delay=target_traffic_delay,
            target_sc_pit_discount=target_sc_pit_discount,
            rival_covered_target=rival_covered_target,
            target_forced_lap=target_forced_lap,
            row_arange=row_arange,
            dry_mask_base=dry_mask_base,
            is_dnf=is_dnf,
            init_dnf_rate=init_dnf_rate,
            rem_soft=rem_soft,
            rem_med=rem_med,
            rem_hard=rem_hard,
            sim_cal=sim_cal,
            heavy_rain_init=heavy_rain_init,
        )
    finally:
        thread_ctx.__exit__(None, None, None)


def _run_coupled_rollouts_loop(
    *,
    grid: SimInitialGrid,
    n_rollouts: int,
    n_cars: int,
    n_laps: int,
    target_idx: int,
    forced_pit_lap: np.ndarray,
    forced_next_comp: np.ndarray,
    is_forced_car: np.ndarray,
    models: SimModelBundle,
    crn: _CRNWorkspace,
    perturbation: SimPerturbation,
    allow_subsequent_stops: bool,
    second_forced_stop: tuple[int, DryCompound] | None,
    team_id: np.ndarray,
    start_comp_code: np.ndarray,
    st_speed: np.ndarray,
    pace_drop_roll: np.ndarray,
    comp_off_arr: np.ndarray,
    comp_off_shifted: np.ndarray,
    cum_time: np.ndarray,
    comp_code: np.ndarray,
    tyre_age: np.ndarray,
    init_age: np.ndarray,
    stint_num: np.ndarray,
    stint_lap: np.ndarray,
    used_soft: np.ndarray,
    used_med: np.ndarray,
    used_hard: np.ndarray,
    used_wet: np.ndarray,
    last_pit: np.ndarray,
    unserved_pen: np.ndarray,
    unserved_dt: np.ndarray,
    stuck_cnt: np.ndarray,
    has_pitted_ever: np.ndarray,
    alpha_fresh: np.ndarray,
    init_comp_off: np.ndarray,
    alpha_curr: np.ndarray,
    beta_curr: np.ndarray,
    just_pitted_prev: np.ndarray,
    prev_gap_ahead: np.ndarray,
    prev_order: np.ndarray,
    prev_sorted_t: np.ndarray,
    neut_rem: np.ndarray,
    neut_kind: np.ndarray,
    target_traffic_delay: np.ndarray,
    target_sc_pit_discount: np.ndarray,
    rival_covered_target: np.ndarray,
    target_forced_lap: int,
    row_arange: np.ndarray,
    dry_mask_base: np.ndarray,
    is_dnf: np.ndarray,
    init_dnf_rate: np.ndarray,
    rem_soft: np.ndarray,
    rem_med: np.ndarray,
    rem_hard: np.ndarray,
    sim_cal: SimCalibrationParams,
    heavy_rain_init: bool,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    s2_lap = second_forced_stop[0] if second_forced_stop is not None else -1
    s2_code = compound_code(second_forced_stop[1]) if second_forced_stop is not None else -1
    prior_w = 4.0
    hard_pit_cnt = np.full(n_rollouts, prior_w * grid.field_hard_pit_share, dtype=float)
    med_pit_cnt = np.full(n_rollouts, prior_w * grid.field_medium_pit_share, dtype=float)
    tot_dry_pit_cnt = np.full(n_rollouts, prior_w, dtype=float)
    rainfall_now = np.full(n_rollouts, int(grid.rainfall), dtype=int)
    active_wet_weather = np.full(n_rollouts, heavy_rain_init, dtype=bool)
    prev_sc_cnt = np.full(n_rollouts, int(grid.prev_sc_count), dtype=int)
    last_sc_lap = np.full(
        n_rollouts,
        (grid.decision_lap - grid.laps_since_sc)
        if (grid.prev_sc_count > 0 and grid.laps_since_sc is not None)
        else -999,
        dtype=int,
    )
    p_sc_given_dnf = models.dnf_hazard.p_sc_given_dnf if models.dnf_hazard is not None else 0.35
    teammate_pairs: dict[int, list[int]] = {}
    for c_i in range(n_cars):
        teammate_pairs.setdefault(int(team_id[c_i]), []).append(c_i)
    for step in range(n_laps):
        ln = grid.decision_lap + 1 + step
        lap_frac = float(np.clip(ln / float(max(grid.total_laps, 1)), 0.0, 1.0))
        laps_rem = float(max(grid.total_laps - ln, 0))

        # 0. Markov rainfall transition.
        if grid.rain_transition_prob > 0.0 or grid.dry_transition_prob > 0.0:
            uw = crn.u_weather[:, step]
            to_rain = (rainfall_now == 0) & (uw < grid.rain_transition_prob)
            to_dry = (rainfall_now == 1) & (uw < grid.dry_transition_prob)
            rainfall_now = np.where(to_rain, 1, np.where(to_dry, 0, rainfall_now))
            active_wet_weather = np.where(
                to_rain, True, np.where(to_dry, False, active_wet_weather)
            )

        # 2a. Lap-start track ordering, gaps, and pack tightness (N, C).
        order = np.argsort(cum_time, axis=1)
        sorted_t = np.take_along_axis(cum_time, order, axis=1)
        inv_order = np.empty_like(order)
        inv_order[row_arange, order] = np.arange(n_cars)[None, :]

        gap_ahead_sorted = np.full((n_rollouts, n_cars), 30.0, dtype=float)
        gap_ahead_sorted[:, 1:] = np.clip(sorted_t[:, 1:] - sorted_t[:, :-1], 0.0, 30.0)
        gap_behind_sorted = np.full((n_rollouts, n_cars), 15.0, dtype=float)
        gap_behind_sorted[:, :-1] = np.clip(sorted_t[:, 1:] - sorted_t[:, :-1], 0.0, 15.0)

        gap_ahead = np.take_along_axis(gap_ahead_sorted, inv_order, axis=1)
        gap_behind = np.take_along_axis(gap_behind_sorted, inv_order, axis=1)
        race_pos = inv_order.astype(float) + 1.0

        sorted_dnf = np.take_along_axis(is_dnf, order, axis=1)
        active_pair_mask = (~sorted_dnf[:, 1:]) & (~sorted_dnf[:, :-1])
        tight_pair_mask = active_pair_mask & (gap_ahead_sorted[:, 1:] <= 1.5)
        n_active_pairs = np.sum(active_pair_mask, axis=1)
        pack_tightness = np.where(
            n_active_pairs > 0,
            np.sum(tight_pair_mask, axis=1) / np.maximum(n_active_pairs, 1),
            0.35,
        )

        # 0b. Causal per-lap DNF attrition.
        any_dnf_lap = np.zeros(n_rollouts, dtype=bool)
        if sim_cal.dnf_rate_scale > 0.0 and np.any(init_dnf_rate > 0.0):
            rain_mult = np.where(rainfall_now[:, None] > 0, 1.35, 1.0)
            p_dnf = np.clip(init_dnf_rate[None, :] * sim_cal.dnf_rate_scale * rain_mult, 0.0, 0.08)
            new_dnf = (~is_dnf) & (init_dnf_rate[None, :] > 0.0) & (crn.u_dnf[:, step, :] < p_dnf)
            if np.any(new_dnf):
                is_dnf |= new_dnf
                cum_time = np.where(new_dnf, cum_time + 10000.0 + laps_rem * 100.0, cum_time)
                any_dnf_lap = np.any(new_dnf, axis=1)

        # 1. Track neutralization update (DNF-coupled + SC-HAWKES v2 / SCB1).
        green_now = neut_rem == 0
        if np.any(green_now) and perturbation.sc_hazard_multiplier > 0.0:
            p_sc = _sc_per_lap_hazard_vec(
                grid,
                models,
                ln,
                perturbation,
                rainfall_now,
                prev_sc_cnt,
                last_sc_lap,
                pack_tightness,
            )
            if np.any(any_dnf_lap):
                p_sc = np.where(
                    any_dnf_lap,
                    np.maximum(p_sc, p_sc_given_dnf * perturbation.sc_hazard_multiplier),
                    p_sc,
                )
            p_sc = np.clip(p_sc, 0.0, 0.75)
            new_neut = green_now & (crn.u_sc[:, step] < p_sc)
            if np.any(new_neut):
                dur = np.where(
                    crn.u_sc_dur[:, step] < 0.5, 2, np.where(crn.u_sc_dur[:, step] < 0.85, 3, 4)
                )
                neut_rem = np.where(new_neut, dur, neut_rem)
                neut_kind = np.where(
                    new_neut, np.where(crn.u_sc_kind[:, step] < 0.55, 2, 1), neut_kind
                )
                prev_sc_cnt = np.where(new_neut, prev_sc_cnt + 1, prev_sc_cnt)
                last_sc_lap = np.where(new_neut, ln + dur - 1, last_sc_lap)
        is_neut_lap = neut_rem > 0
        is_sc_lap = (neut_rem > 0) & (neut_kind == 2)

        # 3. Determine pit stops on lap ln (forced actions + calibrated ML-2 rivals).
        pits_this_lap = np.zeros((n_rollouts, n_cars), dtype=bool)
        for c_i in range(n_cars):
            if forced_pit_lap[c_i] == ln:
                pits_this_lap[:, c_i] = True
        if s2_lap == ln:
            pits_this_lap[:, target_idx] = True

        serve_dt_now = unserved_dt & (step >= 1) & (~pits_this_lap)

        used_two_dry = (used_soft.astype(int) + used_med.astype(int) + used_hard.astype(int)) >= 2
        if laps_rem >= 2.0:
            if allow_subsequent_stops:
                forced_locked = is_forced_car & ((forced_pit_lap < 0) | (ln <= forced_pit_lap + 5))
                if s2_lap > 0 and ln <= s2_lap + 5:
                    forced_locked[target_idx] = True
            else:
                forced_locked = is_forced_car
            weather_switch = (active_wet_weather[:, None] & (comp_code <= 2)) | (
                (~active_wet_weather[:, None]) & (comp_code >= 3)
            )
            min_age_ok = np.where(
                weather_switch,
                tyre_age >= 1.0,
                np.where(is_neut_lap[:, None], tyre_age >= 5.0, tyre_age >= 9.0),
            )
            not_late_compliant = ~(
                (laps_rem <= 4.0) & used_two_dry & (~is_neut_lap[:, None]) & (~weather_switch)
            )
            rival_eligible = (
                (~is_dnf)
                & (~forced_locked[None, :])
                & (~just_pitted_prev)
                & (stint_num <= 3.5)
                & min_age_ok
                & not_late_compliant
                & (~serve_dt_now)
            )
            if np.any(rival_eligible):
                if models.pit_policy is not None:
                    r_idx, c_idx = np.nonzero(rival_eligible)
                    n_el = len(r_idx)
                    c_code_el = comp_code[r_idx, c_idx]
                    gap_a_el = gap_ahead[r_idx, c_idx]
                    gap_b_el = gap_behind[r_idx, c_idx]
                    gap_delta_el = gap_a_el - prev_gap_ahead[r_idx, c_idx]

                    pos_s = inv_order[r_idx, c_idx]
                    ahead_pos = np.maximum(pos_s - 1, 0)
                    ahead_car = order[r_idx, ahead_pos]
                    rival_ahead_pitted = (
                        (pos_s > 0) & ((ln - last_pit[r_idx, ahead_car]) <= 1)
                    ).astype(float)

                    rival_behind_pitted = np.zeros(n_el, dtype=float)
                    teammate_pitted = np.zeros(n_el, dtype=float)
                    field_same_comp_frac = np.zeros(n_el, dtype=float)
                    rejoin_cars = np.zeros(n_el, dtype=float)
                    pack_dist_arr = np.full(n_el, 5.0, dtype=float)

                    for k_el in range(n_el):
                        rr_k = int(r_idx[k_el])
                        cc_k = int(c_idx[k_el])
                        ord_row = prev_order[rr_k]
                        st_row = prev_sorted_t[rr_k]
                        for p_i in range(n_cars):
                            if ord_row[p_i] == cc_k:
                                my_t_prev = st_row[p_i]
                                for q_i in range(p_i + 1, n_cars):
                                    if st_row[q_i] - my_t_prev > 4.5:
                                        break
                                    if ln - int(last_pit[rr_k, int(ord_row[q_i])]) <= 1:
                                        rival_behind_pitted[k_el] = 1.0
                                        break
                                break

                        for mate in teammate_pairs[int(team_id[cc_k])]:
                            if mate != cc_k and (ln - int(last_pit[rr_k, mate])) <= 1:
                                teammate_pitted[k_el] = 1.0
                                break

                        sc_k = int(start_comp_code[cc_k])
                        same_tot = 0
                        same_pit = 0
                        my_t_now = cum_time[rr_k, cc_k]
                        rj = 0
                        min_pack_dist = 20.0
                        for o_c in range(n_cars):
                            if o_c == cc_k or bool(is_dnf[rr_k, o_c]):
                                continue
                            if int(start_comp_code[o_c]) == sc_k:
                                same_tot += 1
                                if has_pitted_ever[rr_k, o_c]:
                                    same_pit += 1
                            g_rj = cum_time[rr_k, o_c] - my_t_now
                            if (grid.pit_lane_loss_s - 3.0) <= g_rj <= (grid.pit_lane_loss_s + 2.5):
                                rj += 1
                            min_pack_dist = min(min_pack_dist, abs(g_rj - grid.pit_lane_loss_s))
                        field_same_comp_frac[k_el] = (
                            float(same_pit) / float(same_tot) if same_tot > 0 else 0.0
                        )
                        rejoin_cars[k_el] = float(min(rj, 5))
                        pack_dist_arr[k_el] = float(min(max(min_pack_dist, 0.0), 20.0))

                    stops_comp_el = np.maximum(stint_num[r_idx, c_idx] - 1.0, 0.0)
                    proj_end_el = tyre_age[r_idx, c_idx] + laps_rem
                    viable_ceil = _viable_laps_vec(c_code_el)
                    u2_el = used_two_dry[r_idx, c_idx]
                    viable_flag_el = (
                        (u2_el | (c_code_el >= 3)) & (proj_end_el <= viable_ceil)
                    ).astype(float)
                    over_viable_el = np.maximum(0.0, proj_end_el - viable_ceil)
                    u_threat_el = (
                        ((gap_b_el <= 3.0) & (rival_behind_pitted > 0.5))
                        | ((gap_b_el <= 2.2) & (tyre_age[r_idx, c_idx] >= 12.0))
                    ).astype(float)

                    x_pit = np.empty((n_el, 31), dtype=float)
                    x_pit[:, 0] = tyre_age[r_idx, c_idx]
                    x_pit[:, 1] = stint_lap[r_idx, c_idx]
                    x_pit[:, 2] = stint_num[r_idx, c_idx]
                    x_pit[:, 3] = lap_frac
                    x_pit[:, 4] = laps_rem
                    x_pit[:, 5] = (c_code_el == 0).astype(float)
                    x_pit[:, 6] = (c_code_el == 1).astype(float)
                    x_pit[:, 7] = (c_code_el == 2).astype(float)
                    x_pit[:, 8] = (c_code_el >= 3).astype(float)
                    x_pit[:, 9] = u2_el.astype(float)
                    x_pit[:, 10] = beta_curr[r_idx, c_idx]
                    x_pit[:, 11] = pace_drop_roll[r_idx, c_idx]
                    x_pit[:, 12] = is_neut_lap[r_idx].astype(float)
                    x_pit[:, 13] = (rainfall_now[r_idx] > 0).astype(float)
                    x_pit[:, 14] = grid.track_temp
                    x_pit[:, 15] = race_pos[r_idx, c_idx]
                    x_pit[:, 16] = gap_a_el
                    x_pit[:, 17] = gap_delta_el
                    x_pit[:, 18] = stuck_cnt[r_idx, c_idx]
                    x_pit[:, 19] = gap_b_el
                    x_pit[:, 20] = rival_ahead_pitted
                    x_pit[:, 21] = rival_behind_pitted
                    x_pit[:, 22] = teammate_pitted
                    x_pit[:, 23] = field_same_comp_frac
                    x_pit[:, 24] = rejoin_cars
                    x_pit[:, 25] = stops_comp_el
                    x_pit[:, 26] = proj_end_el
                    x_pit[:, 27] = viable_flag_el
                    x_pit[:, 28] = over_viable_el
                    x_pit[:, 29] = u_threat_el
                    x_pit[:, 30] = pack_dist_arr

                    n_f_pm2 = getattr(models.pit_policy.pit_model, "n_features_in_", 31)
                    raw_p_pit = _predict_batched_pit_proba(models.pit_policy, x_pit[:, :n_f_pm2])
                    w_sw_el = weather_switch[r_idx, c_idx]
                    need_wet_el = active_wet_weather[r_idx] & (c_code_el <= 2)
                    need_dry_el = (
                        (grid.rainfall > 0) & (~active_wet_weather[r_idx]) & (c_code_el >= 3)
                    )
                    raw_p_pit = np.where(
                        need_wet_el,
                        np.maximum(raw_p_pit, 0.55),
                        np.where(need_dry_el & w_sw_el, np.maximum(raw_p_pit, 0.25), raw_p_pit),
                    )
                    p_pit_el = np.clip(
                        raw_p_pit * sim_cal.pit_prob_scale * perturbation.rival_pit_multiplier,
                        0.0,
                        1.0,
                    )
                    pit_draw = crn.u_pit[r_idx, step, c_idx] < p_pit_el
                    pits_this_lap[r_idx[pit_draw], c_idx[pit_draw]] = True
                else:
                    raw_p_all = _fallback_rival_pit_prob(
                        tyre_age,
                        comp_code,
                        used_two_dry.astype(float),
                        laps_rem,
                        is_neut_lap[:, None].astype(float),
                    )
                    need_wet_all = active_wet_weather[:, None] & (comp_code <= 2)
                    need_dry_all = (
                        (grid.rainfall > 0) & (~active_wet_weather[:, None]) & (comp_code >= 3)
                    )
                    raw_p_all = np.where(
                        need_wet_all,
                        np.maximum(raw_p_all, 0.55),
                        np.where(need_dry_all, np.maximum(raw_p_all, 0.25), raw_p_all),
                    )
                    p_pit_all = np.clip(
                        raw_p_all * sim_cal.pit_prob_scale * perturbation.rival_pit_multiplier,
                        0.0,
                        1.0,
                    )
                    pits_this_lap |= rival_eligible & (crn.u_pit[:, step, :] < p_pit_all)

        if target_forced_lap > 0 and (target_forced_lap + 1 <= ln <= target_forced_lap + 2):
            rival_mask = dry_mask_base.copy()
            rival_mask[:, target_idx] = False
            near_target = np.abs(cum_time - cum_time[:, target_idx : target_idx + 1]) <= 6.0
            rival_covered_target |= np.any(pits_this_lap & rival_mask & near_target, axis=1)

        # 4. Clean-air lap times (N, C). Bound drying wet-tyre extrapolation to <= +5 laps
        # so unpitted inters on a drying track don't extrapolate downward indefinitely.
        fuel_term = grid.fuel_burn_s_per_lap * float(ln)
        if np.any(comp_code >= 3):
            eff_age = np.where(
                (comp_code >= 3) & (beta_curr < 0.0),
                np.minimum(tyre_age, init_age + 5.0),
                tyre_age,
            )
        else:
            eff_age = tyre_age
        rain_slick_pen = np.where(active_wet_weather[:, None] & (comp_code <= 2), 4.5, 0.0)
        clean_lap = (
            alpha_curr
            + beta_curr * eff_age
            - fuel_term
            + rain_slick_pen
            + crn.lap_noise[:, step, :]
        )
        clean_lap = np.where(is_dnf, 180.0, np.clip(clean_lap, 55.0, 180.0))

        lap_dur = clean_lap + np.where(
            just_pitted_prev,
            np.maximum(grid.out_lap_penalty_s + crn.out_lap_noise[:, step, :], 0.0),
            0.0,
        )
        neut_add = np.where(is_sc_lap, _SC_PACE_ADD_S, np.where(is_neut_lap, _VSC_PACE_ADD_S, 0.0))
        lap_dur = np.where(is_dnf, 0.0, lap_dur + neut_add[:, None])

        if np.any(pits_this_lap):
            pit_base = grid.pit_lane_loss_s + crn.pit_noise[:, step, :]
            pit_cost = np.where(is_neut_lap[:, None], pit_base * _SC_PIT_DISCOUNT, pit_base)
            pit_cost = np.maximum(pit_cost, 8.0) + unserved_pen
            lap_dur = np.where(pits_this_lap, lap_dur + pit_cost, lap_dur)
            target_sc_pit_discount |= pits_this_lap[:, target_idx] & is_neut_lap
            unserved_pen = np.where(pits_this_lap, 0.0, unserved_pen)

        if np.any(serve_dt_now):
            dt_cost = np.maximum(grid.pit_lane_loss_s - 2.5, 10.0)
            lap_dur = np.where(serve_dt_now, lap_dur + dt_cost, lap_dur)
            unserved_dt = np.where(serve_dt_now, False, unserved_dt)

        # 5. Coupled overtaking & traffic-rejoin blocking on green-flag laps (ML-3).
        cand_finish = cum_time + lap_dur
        if np.any(~is_neut_lap):
            green_rows = ~is_neut_lap
            s_start_t = sorted_t
            s_fin = np.take_along_axis(cand_finish, order, axis=1)
            s_clean = np.take_along_axis(clean_lap, order, axis=1)
            s_pit = np.take_along_axis(pits_this_lap | serve_dt_now | is_dnf, order, axis=1)
            s_age = np.take_along_axis(tyre_age, order, axis=1)
            s_comp = np.take_along_axis(comp_code, order, axis=1)
            s_speed = st_speed[order]

            gap_pairs = s_start_t[:, 1:] - s_start_t[:, :-1]
            pace_delta_pairs = s_clean[:, :-1] - s_clean[:, 1:]
            would_cross = s_fin[:, 1:] < (s_fin[:, :-1] + _MIN_BLOCKED_GAP_S)
            battle_mask = (
                green_rows[:, None]
                & (~s_pit[:, :-1])
                & (~s_pit[:, 1:])
                & (
                    (gap_pairs <= 1.0)
                    | would_cross
                    | ((gap_pairs <= 1.8) & (pace_delta_pairs > 0.1))
                )
            )
            if np.any(battle_mask):
                br, bp = np.nonzero(battle_mask)
                gap_b = np.clip(gap_pairs[br, bp], 0.05, 4.0)
                pace_b = np.clip(pace_delta_pairs[br, bp], -4.0, 4.0)
                age_d_b = s_age[br, bp] - s_age[br, bp + 1]
                comp_d_b = comp_off_arr[s_comp[br, bp]] - comp_off_arr[s_comp[br, bp + 1]]
                spd_d_b = s_speed[br, bp + 1] - s_speed[br, bp]

                def_gap_ahead = np.full(len(br), 10.0, dtype=float)
                has_ahead = bp > 0
                if np.any(has_ahead):
                    def_gap_ahead[has_ahead] = np.clip(
                        gap_pairs[br[has_ahead], bp[has_ahead] - 1], 0.0, 15.0
                    )
                def_drs_train = (def_gap_ahead <= 1.0).astype(float)

                if models.overtake is not None:
                    x_ov = np.empty((len(br), 11), dtype=float)
                    x_ov[:, 0] = gap_b
                    x_ov[:, 1] = pace_b
                    x_ov[:, 2] = age_d_b
                    x_ov[:, 3] = comp_d_b
                    x_ov[:, 4] = spd_d_b
                    x_ov[:, 5] = def_drs_train
                    x_ov[:, 6] = def_gap_ahead
                    x_ov[:, 7] = (gap_b <= 1.0).astype(float)
                    x_ov[:, 8] = grid.circuit_overtake_rate
                    x_ov[:, 9] = lap_frac
                    x_ov[:, 10] = (rainfall_now[br] > 0).astype(float)
                    p_pass_b, delay_b = _predict_batched_overtake(models.overtake, x_ov)
                else:
                    p_pass_b, delay_b = _fallback_overtake(
                        gap_b, pace_b, age_d_b, grid.circuit_overtake_rate, def_drs_train
                    )
                p_pass_b = _shift_binary_probs(p_pass_b, sim_cal.overtake_logit_shift)

                pass_mat = np.ones((n_rollouts, n_cars - 1), dtype=bool)
                delay_mat = np.zeros((n_rollouts, n_cars - 1), dtype=float)
                att_cars = order[br, bp + 1]
                passed_b = crn.u_pass[br, step, att_cars] < p_pass_b
                pass_mat[br, bp] = passed_b
                delay_mat[br, bp] = np.clip(delay_b, 0.0, 2.2)

                for p in range(n_cars - 1):
                    blk = battle_mask[:, p] & (~pass_mat[:, p])
                    if not np.any(blk):
                        continue
                    before_fin = s_fin[blk, p + 1]
                    min_behind = s_fin[blk, p] + _MIN_BLOCKED_GAP_S
                    with_delay = np.maximum(before_fin + delay_mat[blk, p], min_behind)
                    added = np.maximum(with_delay - before_fin, 0.0)
                    s_fin[blk, p + 1] = with_delay

                    att_is_target = order[blk, p + 1] == target_idx
                    if np.any(att_is_target):
                        blk_rows = np.nonzero(blk)[0]
                        target_traffic_delay[blk_rows[att_is_target]] += added[att_is_target]

            cand_finish = np.take_along_axis(s_fin, inv_order, axis=1)

        if np.any(is_sc_lap):
            sc_cf = float(np.clip(sim_cal.sc_compress_factor, 0.1, 1.0))
            for s_row in np.nonzero(is_sc_lap)[0]:
                active_cars = [int(c) for c in order[s_row] if not bool(is_dnf[s_row, c])]
                if len(active_cars) <= 1:
                    continue
                active_cars.sort(key=lambda c: cand_finish[s_row, c])
                orig_prev = cand_finish[s_row, active_cars[0]]
                comp_prev = orig_prev
                for c_i in active_cars[1:]:
                    cur_orig = cand_finish[s_row, c_i]
                    g = max(cur_orig - orig_prev, 0.0)
                    comp_g = 0.8 + sc_cf * (g - 0.8) if g > 0.8 else g
                    comp_prev += comp_g
                    cand_finish[s_row, c_i] = comp_prev
                    orig_prev = cur_orig

        prev_order = order
        prev_sorted_t = sorted_t
        cum_time = cand_finish
        prev_gap_ahead = gap_ahead
        pace_drop_roll = 0.5 * pace_drop_roll + 0.5 * np.clip(3.0 * beta_curr, -0.5, 2.0)
        stuck_cnt = np.where(
            (gap_ahead < 1.5) & (~pits_this_lap) & (~just_pitted_prev),
            np.minimum(stuck_cnt + 1.0, 15.0),
            0.0,
        )

        # 6. Apply tyre compound switches for all cars that pitted on lap ln.
        if np.any(pits_this_lap):
            pr, pc = np.nonzero(pits_this_lap)
            prev_comp = comp_code[pr, pc]
            new_c = np.full(len(pr), 2, dtype=int)

            is_f_pit = (forced_pit_lap[pc] == ln) & (forced_next_comp[pc] >= 0)
            new_c[is_f_pit] = forced_next_comp[pc[is_f_pit]]
            is_s2_pit = (s2_lap == ln) & (pc == target_idx) & (s2_code >= 0)
            if np.any(is_s2_pit):
                new_c[is_s2_pit] = s2_code

            is_rain_pit = active_wet_weather[pr] & (~is_f_pit) & (~is_s2_pit)
            new_c[is_rain_pit] = 3

            riv_mask = (~is_f_pit) & (~is_s2_pit) & (~is_rain_pit)
            if np.any(riv_mask):
                rr, rc = pr[riv_mask], pc[riv_mask]
                cc_r = comp_code[rr, rc]
                if models.pit_policy is not None:
                    x_cm = np.empty((len(rr), 17), dtype=float)
                    x_cm[:, 0] = (cc_r == 0).astype(float)
                    x_cm[:, 1] = (cc_r == 1).astype(float)
                    x_cm[:, 2] = (cc_r == 2).astype(float)
                    x_cm[:, 3] = laps_rem
                    x_cm[:, 4] = lap_frac
                    x_cm[:, 5] = stint_num[rr, rc]
                    x_cm[:, 6] = used_two_dry[rr, rc].astype(float)
                    x_cm[:, 7] = used_soft[rr, rc].astype(float)
                    x_cm[:, 8] = used_med[rr, rc].astype(float)
                    x_cm[:, 9] = used_hard[rr, rc].astype(float)
                    x_cm[:, 10] = beta_curr[rr, rc]
                    x_cm[:, 11] = grid.track_temp
                    x_cm[:, 12] = hard_pit_cnt[rr] / np.maximum(tot_dry_pit_cnt[rr], 1.0)
                    x_cm[:, 13] = med_pit_cnt[rr] / np.maximum(tot_dry_pit_cnt[rr], 1.0)
                    x_cm[:, 14] = np.maximum(rem_soft[rr, rc], 0).astype(float)
                    x_cm[:, 15] = np.maximum(rem_med[rr, rc], 0).astype(float)
                    x_cm[:, 16] = np.maximum(rem_hard[rr, rc], 0).astype(float)
                    n_fc = getattr(models.pit_policy.compound_model, "n_features_in_", 17)
                    probs_c = models.pit_policy.predict_compound_proba_ml(x_cm[:, :n_fc])
                else:
                    probs_c = np.broadcast_to(
                        np.array([0.20, 0.35, 0.45], dtype=float), (len(rr), 3)
                    ).copy()

                dry_late = (rainfall_now[rr] == 0) & (laps_rem <= TWO_COMPOUND_FINAL_STOP_LAPS)
                need_rule = dry_late & (~used_two_dry[rr, rc]) & (~used_wet[rr, rc]) & (cc_r <= 2)
                if np.any(need_rule):
                    nr_idx = np.nonzero(need_rule)[0]
                    probs_c[nr_idx, cc_r[nr_idx]] = 0.0
                    rsum = probs_c[nr_idx].sum(axis=1, keepdims=True)
                    ok = rsum[:, 0] > 0.0
                    probs_c[nr_idx[ok]] /= rsum[ok]

                u_c = crn.u_comp[rr, step, rc]
                chosen = np.where(
                    u_c < probs_c[:, 0], 0, np.where(u_c < probs_c[:, 0] + probs_c[:, 1], 1, 2)
                )
                new_c[riv_mask] = chosen

            comp_code[pr, pc] = new_c
            np.add.at(tot_dry_pit_cnt, pr, (new_c <= 2).astype(float))
            np.add.at(hard_pit_cnt, pr, (new_c == 2).astype(float))
            np.add.at(med_pit_cnt, pr, (new_c == 1).astype(float))
            rem_soft[pr, pc] = np.where(
                new_c == 0, np.maximum(rem_soft[pr, pc] - 1, 0), rem_soft[pr, pc]
            )
            rem_med[pr, pc] = np.where(
                new_c == 1, np.maximum(rem_med[pr, pc] - 1, 0), rem_med[pr, pc]
            )
            rem_hard[pr, pc] = np.where(
                new_c == 2, np.maximum(rem_hard[pr, pc] - 1, 0), rem_hard[pr, pc]
            )
            tyre_age[pr, pc] = 0.0
            stint_lap[pr, pc] = 1.0
            stint_num[pr, pc] += 1.0
            last_pit[pr, pc] = ln
            has_pitted_ever[pr, pc] = True
            used_soft[pr, pc] |= new_c == 0
            used_med[pr, pc] |= new_c == 1
            used_hard[pr, pc] |= new_c == 2
            used_wet[pr, pc] |= new_c >= 3

            # Anchor new slick intercept properly for dry stints vs wet-to-dry crossovers.
            from_wet = (prev_comp >= 3) & (new_c <= 2)
            to_wet = (prev_comp <= 2) & (new_c >= 3)
            new_u = np.minimum(new_c, 2)
            dry_next_alpha = alpha_fresh[pr, pc] + (comp_off_shifted[new_u] - init_comp_off[pr, pc])
            if np.any(from_wet):
                curr_pace_at_pit = alpha_curr[pr, pc] + beta_curr[pr, pc] * eff_age[pr, pc]
                drying_prog = float(np.clip((ln - grid.decision_lap) / 5.0, 0.20, 1.0))
                crossover_shift = np.where(
                    rainfall_now[pr] == 0, 0.55 * grid.wet_to_dry_pace_gain_s * drying_prog, 1.8
                )
                wet_next_alpha = curr_pace_at_pit + crossover_shift + comp_off_shifted[new_u]
                alpha_curr[pr, pc] = np.where(
                    from_wet,
                    wet_next_alpha,
                    np.where(to_wet, alpha_fresh[pr, pc] + 3.0, dry_next_alpha),
                )
                # Refresh anchor for any subsequent dry-to-dry stops after crossover.
                alpha_fresh[pr, pc] = np.where(
                    from_wet, wet_next_alpha - comp_off_shifted[new_u], alpha_fresh[pr, pc]
                )
                init_comp_off[pr, pc] = np.where(from_wet, 0.0, init_comp_off[pr, pc])
            else:
                alpha_curr[pr, pc] = np.where(to_wet, alpha_fresh[pr, pc] + 3.0, dry_next_alpha)

            beta_curr[pr, pc] = crn.beta_new_draws[pr, pc, new_u]

        stay_mask = ~pits_this_lap
        tyre_age = np.where(stay_mask, tyre_age + 1.0, 0.0)
        stint_lap = np.where(stay_mask, stint_lap + 1.0, 1.0)
        just_pitted_prev = pits_this_lap
        neut_rem = np.maximum(neut_rem - 1, 0)
        neut_kind = np.where(neut_rem == 0, 0, neut_kind)

    used_two_end = (used_soft.astype(int) + used_med.astype(int) + used_hard.astype(int)) >= 2
    fia_comp_pen = np.where(
        (grid.rainfall == 0) & (~used_two_end) & (~used_wet), _FIA_TWO_COMPOUND_PENALTY_S, 0.0
    )
    final_time = (
        cum_time
        + unserved_pen
        + fia_comp_pen
        + np.where(unserved_dt, _DRIVE_THROUGH_UNSERVED_PENALTY_S, 0.0)
    )
    final_order = np.argsort(final_time, axis=1)
    final_ranks = np.empty_like(final_order)
    final_ranks[row_arange, final_order] = np.arange(1, n_cars + 1)[None, :]
    return (
        final_ranks,
        final_time,
        target_traffic_delay,
        target_sc_pit_discount,
        rival_covered_target,
    )


def _positions_to_points(positions: np.ndarray) -> np.ndarray:
    pts = np.zeros(len(positions), dtype=float)
    for rank, score in enumerate(FIA_POINTS_TABLE, start=1):
        pts[positions == rank] = score
    return pts


def simulate_20car_rollouts(
    grid: SimInitialGrid,
    action: TargetPitAction,
    models: SimModelBundle | None = None,
    *,
    horizon_end_lap: int | None = None,
    n_rollouts: int = 1000,
    seed: int = 42,
    perturbation: SimPerturbation | None = None,
    extra_forced_actions: dict[int, tuple[int | None, DryCompound | None]] | None = None,
) -> SimRolloutSummary:
    """Run N coupled 20-car Monte Carlo rollouts for one counterfactual target pit action."""
    if n_rollouts < 1:
        raise ValueError("n_rollouts must be >= 1")
    end_lap = grid.total_laps if horizon_end_lap is None else min(horizon_end_lap, grid.total_laps)
    if end_lap <= grid.decision_lap:
        raise ValueError("horizon_end_lap must be > grid.decision_lap")

    t0 = time.perf_counter()
    pert = perturbation if perturbation is not None else SimPerturbation()
    bundle = models if models is not None else SimModelBundle()
    n_laps = end_lap - grid.decision_lap
    crn = _sample_crn_workspace(grid, n_rollouts, n_laps, seed, pert, bundle.sim_cal)

    forced: dict[int, tuple[int | None, DryCompound | None]] = (
        dict(extra_forced_actions) if extra_forced_actions is not None else {}
    )
    forced[action.driver_number] = (action.pit_lap, action.next_compound)

    ranks, final_time, traffic, sc_disc, cover = _run_coupled_rollouts_raw(
        grid=grid,
        forced_actions=forced,
        target_driver=action.driver_number,
        models=bundle,
        crn=crn,
        horizon_end_lap=end_lap,
        perturbation=pert,
    )
    runtime_ms = (time.perf_counter() - t0) * 1000.0
    target_idx = next(i for i, c in enumerate(grid.cars) if c.driver_number == action.driver_number)
    pos = ranks[:, target_idx]
    gap_w = np.maximum(final_time[:, target_idx] - np.min(final_time, axis=1), 0.0)

    car = next(c for c in grid.cars if c.driver_number == action.driver_number)
    points = _positions_to_points(pos)
    unique_pos, counts = np.unique(pos, return_counts=True)
    pos_probs = {int(p): float(cnt / n_rollouts) for p, cnt in zip(unique_pos, counts, strict=True)}

    return SimRolloutSummary(
        driver_number=car.driver_number,
        driver_code=car.driver_code,
        action_label=action.label,
        candidate_pit_lap=action.pit_lap,
        next_compound=action.next_compound,
        n_rollouts=n_rollouts,
        horizon_end_lap=end_lap,
        runtime_ms=round(runtime_ms, 2),
        expected_finish_pos=float(np.mean(pos)),
        p10_finish_pos=float(np.percentile(pos, 10)),
        p50_finish_pos=float(np.percentile(pos, 50)),
        p90_finish_pos=float(np.percentile(pos, 90)),
        expected_points=float(np.mean(points)),
        prob_win=float(np.mean(pos == 1)),
        prob_podium=float(np.mean(pos <= 3)),
        prob_points=float(np.mean(pos <= 10)),
        finish_pos_probs=pos_probs,
        expected_gap_to_winner_s=float(np.mean(gap_w)),
        expected_traffic_delay_s=float(np.mean(traffic)),
        prob_sc_pit_discount=float(np.mean(sc_disc)),
        rival_cover_rate=float(np.mean(cover)),
    )


def sweep_pit_window_regret(
    grid: SimInitialGrid,
    driver_number: int,
    candidate_pit_laps: list[int | None],
    next_compound: DryCompound,
    *,
    actual_pit_lap: int | None = None,
    models: SimModelBundle | None = None,
    horizon_end_lap: int | None = None,
    n_rollouts: int = 1000,
    seed: int = 42,
    include_sensitivity: bool = True,
) -> PitWindowRegretCurve:
    """Evaluate candidate pit laps under Common Random Numbers and sensitivity perturbations."""
    end_lap = grid.total_laps if horizon_end_lap is None else min(horizon_end_lap, grid.total_laps)
    if end_lap <= grid.decision_lap:
        raise ValueError("horizon_end_lap must be > grid.decision_lap")
    valid_cands = [
        pl for pl in candidate_pit_laps if pl is None or (grid.decision_lap < pl < end_lap)
    ]
    if not valid_cands:
        raise ValueError("No valid candidate_pit_laps inside (decision_lap, horizon_end_lap)")

    bundle = models if models is not None else SimModelBundle()
    n_laps = end_lap - grid.decision_lap

    def _run_sweep(
        pert: SimPerturbation,
        n_mc: int,
    ) -> tuple[list[SimRolloutSummary], list[np.ndarray]]:
        crn = _sample_crn_workspace(grid, n_mc, n_laps, seed, pert, bundle.sim_cal)
        car = next(c for c in grid.cars if c.driver_number == driver_number)
        summaries: list[SimRolloutSummary] = []
        pos_arrays: list[np.ndarray] = []
        for pl in valid_cands:
            t0 = time.perf_counter()
            label: Literal["ACTUAL_PIT_LAP_SIMULATED", "SIMULATED_COUNTERFACTUAL"] = (
                "ACTUAL_PIT_LAP_SIMULATED"
                if (actual_pit_lap is not None and pl == actual_pit_lap)
                else "SIMULATED_COUNTERFACTUAL"
            )
            ranks, final_time, traffic, sc_disc, cover = _run_coupled_rollouts_raw(
                grid=grid,
                forced_actions={driver_number: (pl, next_compound if pl is not None else None)},
                target_driver=driver_number,
                models=bundle,
                crn=crn,
                horizon_end_lap=end_lap,
                perturbation=pert,
            )
            rt_ms = (time.perf_counter() - t0) * 1000.0
            target_idx = next(
                i for i, c in enumerate(grid.cars) if c.driver_number == driver_number
            )
            pos = ranks[:, target_idx]
            gap_w = np.maximum(final_time[:, target_idx] - np.min(final_time, axis=1), 0.0)
            pts = _positions_to_points(pos)
            u_p, cnts = np.unique(pos, return_counts=True)
            pos_probs = {int(p): float(cnt / n_mc) for p, cnt in zip(u_p, cnts, strict=True)}
            summaries.append(
                SimRolloutSummary(
                    driver_number=car.driver_number,
                    driver_code=car.driver_code,
                    action_label=label,
                    candidate_pit_lap=pl,
                    next_compound=next_compound if pl is not None else None,
                    n_rollouts=n_mc,
                    horizon_end_lap=end_lap,
                    runtime_ms=round(rt_ms, 2),
                    expected_finish_pos=float(np.mean(pos)),
                    p10_finish_pos=float(np.percentile(pos, 10)),
                    p50_finish_pos=float(np.percentile(pos, 50)),
                    p90_finish_pos=float(np.percentile(pos, 90)),
                    expected_points=float(np.mean(pts)),
                    prob_win=float(np.mean(pos == 1)),
                    prob_podium=float(np.mean(pos <= 3)),
                    prob_points=float(np.mean(pos <= 10)),
                    finish_pos_probs=pos_probs,
                    expected_gap_to_winner_s=float(np.mean(gap_w)),
                    expected_traffic_delay_s=float(np.mean(traffic)),
                    prob_sc_pit_discount=float(np.mean(sc_disc)),
                    rival_cover_rate=float(np.mean(cover)),
                )
            )
            pos_arrays.append(pos)
        return summaries, pos_arrays

    options, pos_arrays = _run_sweep(SimPerturbation(), n_rollouts)
    best_idx = max(
        range(len(options)),
        key=lambda i: (options[i].expected_points, -options[i].expected_finish_pos),
    )
    best_opt = options[best_idx]
    regret = [max(0.0, best_opt.expected_points - opt.expected_points) for opt in options]

    actual_idx = next(
        (
            i
            for i, pl in enumerate(valid_cands)
            if actual_pit_lap is not None and pl == actual_pit_lap
        ),
        best_idx,
    )
    actual_pos_arr = pos_arrays[actual_idx]
    prob_better = [float(np.mean(arr < actual_pos_arr)) for arr in pos_arrays]

    sensitivity: list[SensitivityEntry] = []
    if include_sensitivity:
        sens_n = min(n_rollouts, 400)
        if sens_n == n_rollouts:
            sens_base_best = best_opt
        else:
            sens_base_opts, _ = _run_sweep(SimPerturbation(), sens_n)
            sens_base_best = max(
                sens_base_opts, key=lambda o: (o.expected_points, -o.expected_finish_pos)
            )
        pert_specs: tuple[tuple[str, SimPerturbation], ...] = (
            ("new_compound_0.25s_slower", SimPerturbation(compound_offset_shift_s=+0.25)),
            ("new_compound_0.25s_faster", SimPerturbation(compound_offset_shift_s=-0.25)),
            ("sc_vsc_hazard_disabled", SimPerturbation(sc_hazard_multiplier=0.0)),
            ("rival_pit_aggression_1.35x", SimPerturbation(rival_pit_multiplier=1.35)),
            ("pit_stop_variance_1.5x", SimPerturbation(stop_std_multiplier=1.5)),
        )
        for name, pert in pert_specs:
            p_opts, _ = _run_sweep(pert, sens_n)
            p_best = max(p_opts, key=lambda o: (o.expected_points, -o.expected_finish_pos))
            shift = (
                (p_best.candidate_pit_lap - sens_base_best.candidate_pit_lap)
                if (
                    p_best.candidate_pit_lap is not None
                    and sens_base_best.candidate_pit_lap is not None
                )
                else 0
            )
            sensitivity.append(
                SensitivityEntry(
                    perturbation=name,
                    best_pit_lap=p_best.candidate_pit_lap,
                    best_expected_points=p_best.expected_points,
                    delta_best_points_vs_baseline=(
                        p_best.expected_points - sens_base_best.expected_points
                    ),
                    optimal_lap_shift=shift,
                )
            )

    car = next(c for c in grid.cars if c.driver_number == driver_number)
    return PitWindowRegretCurve(
        session_key=grid.session_key,
        year=grid.year,
        circuit=grid.circuit,
        driver_number=car.driver_number,
        driver_code=car.driver_code,
        decision_lap=grid.decision_lap,
        actual_pit_lap=actual_pit_lap,
        horizon_end_lap=end_lap,
        n_rollouts=n_rollouts,
        best_pit_lap=best_opt.candidate_pit_lap,
        best_expected_points=best_opt.expected_points,
        options=options,
        regret_points_by_option=regret,
        prob_better_pos_than_actual_by_option=prob_better,
        sensitivity=sensitivity,
    )


def simulate_undercut_pair_probability(
    grid: SimInitialGrid,
    driver_b: int,
    driver_a: int,
    pit_lap_b: int,
    pit_lap_a: int,
    comp_b_new: DryCompound,
    comp_a_new: DryCompound | None = None,
    *,
    models: SimModelBundle | None = None,
    n_rollouts: int = 250,
    seed: int = 19,
) -> tuple[float, float]:
    """Simulate P(driver_b ahead of driver_a) and expected post-gap using full 20-car coupling."""
    eval_lap = min(pit_lap_a + 1, grid.total_laps)
    if eval_lap <= grid.decision_lap:
        raise ValueError("eval_lap must be > grid.decision_lap")
    dn_to_idx = {car.driver_number: idx for idx, car in enumerate(grid.cars)}
    if driver_b not in dn_to_idx or driver_a not in dn_to_idx:
        raise ValueError("Both driver_b and driver_a must be present in SimInitialGrid")

    bundle = models if models is not None else SimModelBundle()
    pert = SimPerturbation(sc_hazard_multiplier=0.0)
    n_laps = eval_lap - grid.decision_lap
    crn = _sample_crn_workspace(grid, n_rollouts, n_laps, seed, pert, bundle.sim_cal)

    idx_b = dn_to_idx[driver_b]
    idx_a = dn_to_idx[driver_a]
    ranks, final_time, _, _, _ = _run_coupled_rollouts_raw(
        grid=grid,
        forced_actions={
            driver_b: (pit_lap_b, comp_b_new),
            driver_a: (pit_lap_a, comp_a_new),
        },
        target_driver=driver_b,
        models=bundle,
        crn=crn,
        horizon_end_lap=eval_lap,
        perturbation=pert,
        allow_subsequent_stops=False,
    )
    n_wins = float(np.sum(ranks[:, idx_b] < ranks[:, idx_a]))
    prob_b_ahead = (n_wins + 1.0) / float(n_rollouts + 2)
    exp_post_gap = float(np.mean(final_time[:, idx_b] - final_time[:, idx_a]))
    return prob_b_ahead, exp_post_gap


def sweep_joint_strategy_grid(
    grid: SimInitialGrid,
    driver_number: int,
    stop1_laps: list[int],
    stop1_compounds: list[DryCompound],
    stop2_laps: list[int] | None = None,
    stop2_compounds: list[DryCompound] | None = None,
    *,
    models: SimModelBundle | None = None,
    horizon_end_lap: int | None = None,
    n_rollouts: int = 300,
    seed: int = 42,
    top_k: int = 8,
) -> list[JointStrategyOption]:
    """Compare legal 1-stop and 2-stop target plans under shared Common Random Numbers."""
    if n_rollouts < 1:
        raise ValueError("n_rollouts must be >= 1")
    end_lap = grid.total_laps if horizon_end_lap is None else min(horizon_end_lap, grid.total_laps)
    if end_lap <= grid.decision_lap + 2:
        raise ValueError("horizon_end_lap must leave room for pit candidates after decision_lap")

    car = next((c for c in grid.cars if c.driver_number == driver_number), None)
    if car is None:
        raise ValueError(f"Target driver {driver_number} is not in SimInitialGrid")
    target_idx = next(i for i, c in enumerate(grid.cars) if c.driver_number == driver_number)

    init_used: set[str] = set()
    if car.used_soft:
        init_used.add("SOFT")
    if car.used_medium:
        init_used.add("MEDIUM")
    if car.used_hard:
        init_used.add("HARD")

    candidates: list[tuple[str, int, DryCompound, int | None, DryCompound | None]] = []
    seen: set[tuple[int, DryCompound, int | None, DryCompound | None]] = set()

    skip_dry_two = (grid.rainfall != 0) or car.used_wet_ever
    for s1_lap in stop1_laps:
        if not (grid.decision_lap < s1_lap < end_lap - 1):
            continue
        for s1_comp in stop1_compounds:
            if not skip_dry_two and len(init_used | {s1_comp}) < 2:
                continue
            key1 = (s1_lap, s1_comp, None, None)
            if key1 not in seen:
                seen.add(key1)
                candidates.append((f"1-stop ({s1_comp})", s1_lap, s1_comp, None, None))

    if stop2_laps is not None and stop2_compounds is not None:
        for s1_lap in stop1_laps:
            if not (grid.decision_lap < s1_lap < end_lap - 9):
                continue
            for s1_comp in stop1_compounds:
                for s2_lap in stop2_laps:
                    if s2_lap < s1_lap + 8 or s2_lap >= end_lap - 1:
                        continue
                    for s2_comp in stop2_compounds:
                        if not skip_dry_two and len(init_used | {s1_comp, s2_comp}) < 2:
                            continue
                        key2 = (s1_lap, s1_comp, s2_lap, s2_comp)
                        if key2 not in seen:
                            seen.add(key2)
                            label = f"2-stop ({s1_comp} -> {s2_comp})"
                            candidates.append((label, s1_lap, s1_comp, s2_lap, s2_comp))

    if not candidates:
        return []

    bundle = models if models is not None else SimModelBundle()
    n_laps = end_lap - grid.decision_lap
    crn = _sample_crn_workspace(grid, n_rollouts, n_laps, seed, SimPerturbation(), bundle.sim_cal)
    pert = SimPerturbation()

    options: list[JointStrategyOption] = []
    for label, s1_lap, s1_comp, s2_lap, s2_comp in candidates:
        s2_pair = (s2_lap, s2_comp) if (s2_lap is not None and s2_comp is not None) else None
        ranks, _, traffic, _, _ = _run_coupled_rollouts_raw(
            grid=grid,
            forced_actions={driver_number: (s1_lap, s1_comp)},
            target_driver=driver_number,
            models=bundle,
            crn=crn,
            horizon_end_lap=end_lap,
            perturbation=pert,
            allow_subsequent_stops=False,
            second_forced_stop=s2_pair,
        )
        pos = ranks[:, target_idx]
        pts = _positions_to_points(pos)
        options.append(
            JointStrategyOption(
                plan_label=label,
                stop1_lap=s1_lap,
                stop1_compound=s1_comp,
                stop2_lap=s2_lap,
                stop2_compound=s2_comp,
                expected_finish_pos=float(np.mean(pos)),
                expected_points=float(np.mean(pts)),
                prob_podium=float(np.mean(pos <= 3)),
                expected_traffic_delay_s=float(np.mean(traffic)),
            )
        )

    options.sort(
        key=lambda o: (-o.expected_points, o.expected_finish_pos, -o.prob_podium),
    )
    return options[:top_k]
