"""Causal pivot-lap replay and Monte Carlo simulated counterfactual pit-window sweep."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from f1_core.core.types import RaceData
from f1_core.models.pace_bayes import HierarchicalOnlineForecaster, PriorParams


@dataclass(frozen=True)
class ActualStintEvaluation:
    driver_code: str
    driver_number: int
    decision_lap: int
    actual_pit_lap: int
    stint_compound_before: str
    stint_compound_after: str
    scored_laps: int
    predicted_remaining_pre_pit_time_s: float
    predicted_remaining_pre_pit_std_s: float
    actual_remaining_pre_pit_time_s: float
    actual_pre_pit_error_s: float
    predicted_post_pit_5lap_time_s: float | None
    actual_post_pit_5lap_time_s: float | None


@dataclass(frozen=True)
class CounterfactualPitOption:
    candidate_pit_lap: int
    label: str  # Explicitly tagged as SIMULATED_COUNTERFACTUAL (or ACTUAL_PIT_LAP_SIMULATED)
    expected_window_time_s: float
    std_window_time_s: float
    p10_window_time_s: float
    p90_window_time_s: float
    prob_faster_than_actual_lap: float
    prob_sc_discount: float
    expected_traffic_rejoin_penalty_s: float


@dataclass(frozen=True)
class ReplayCaseStudy:
    year: int
    circuit: str
    session_key: int
    driver_code: str
    driver_number: int
    decision_lap: int
    actual_pit_lap: int
    horizon_end_lap: int
    causal_slope_mean: float
    causal_slope_std: float
    pooled_new_compound_slope_mean: float
    pooled_new_compound_slope_std: float
    actual_evaluation: ActualStintEvaluation
    counterfactual_sweep: list[CounterfactualPitOption]
    sensitivity_notes: dict[str, float]


def run_causal_case_study(
    race: RaceData,
    priors: PriorParams,
    driver_number: int,
    decision_lap: int,
    actual_pit_lap: int,
    new_compound: str,
    window_end_lap: int,
    candidate_offsets: tuple[int, ...] = (-3, -2, -1, 0, 1, 2, 3, 4, 5),
    n_mc: int = 2000,
    seed: int = 42,
) -> ReplayCaseStudy:
    """Rewind race strictly to decision_lap; score actual path AND simulate counterfactuals."""
    lap_map = {(lp.driver_number, lp.lap_number): lp for lp in race.laps}
    dec_lap_rec = lap_map[(driver_number, decision_lap)]
    cutoff_ts = dec_lap_rec.finish_ts

    # Strictly causal replay: feed ONLY laps with finish_ts <= cutoff_ts!
    model = HierarchicalOnlineForecaster(priors, pooling_mode="team_adaptive")
    model.reset(race.circuit)
    for lp in race.laps:
        if lp.finish_ts <= cutoff_ts:
            model.observe(lp)

    post = model.posterior(driver_number)
    if post is None:
        raise ValueError(f"No causal posterior for driver {driver_number} at lap {decision_lap}")
    mean_vec, cov_mat = post
    new_slope_m, new_slope_v = model._pooled_compound_prior(
        new_compound, exclude_key=(driver_number, dec_lap_rec.stint_number + 1)
    )

    # 1. SCORED PREDICTION AGAINST ACTUAL OUTCOME (pre-pit clean laps)
    pre_pit_laps = max(0, actual_pit_lap - 1 - decision_lap)
    if pre_pit_laps > 0:
        fc_pre = model.predict_cumulative(driver_number, pre_pit_laps)
        if fc_pre is None:
            raise ValueError(f"Missing cumulative forecast for driver {driver_number}")
        actual_pre_laps = [
            lap_map[(driver_number, ln)]
            for ln in range(decision_lap + 1, actual_pit_lap)
            if (driver_number, ln) in lap_map
        ]
        actual_pre_time = sum(x.lap_duration for x in actual_pre_laps)
        pred_pre_time = fc_pre.mean
        pred_pre_std = fc_pre.std
    else:
        actual_pre_time = 0.0
        pred_pre_time = 0.0
        pred_pre_std = 0.0

    # Also score post-pit 5 clean laps using ONLY Lap decision_lap knowledge
    comp_off = priors.compound_pace_offset_vs_medium
    comp_shift = comp_off.get(new_compound, 0.0) - comp_off.get(dec_lap_rec.compound, 0.0)
    post_actual_laps = [
        lap_map[(driver_number, ln)]
        for ln in range(actual_pit_lap + 2, actual_pit_lap + 7)
        if (driver_number, ln) in lap_map and lap_map[(driver_number, ln)].is_clean
    ]
    if len(post_actual_laps) == 5:
        actual_post_5 = sum(x.lap_duration for x in post_actual_laps)
        pred_post_5 = 0.0
        for idx, ln in enumerate(range(actual_pit_lap + 2, actual_pit_lap + 7), start=1):
            pred_post_5 += (
                float(mean_vec[0])
                + comp_shift
                + new_slope_m * float(idx)
                - priors.fuel_burn_s_per_lap * float(ln)
            )
    else:
        actual_post_5 = None
        pred_post_5 = None

    actual_eval = ActualStintEvaluation(
        driver_code=dec_lap_rec.driver_code,
        driver_number=driver_number,
        decision_lap=decision_lap,
        actual_pit_lap=actual_pit_lap,
        stint_compound_before=dec_lap_rec.compound,
        stint_compound_after=new_compound,
        scored_laps=pre_pit_laps,
        predicted_remaining_pre_pit_time_s=pred_pre_time,
        predicted_remaining_pre_pit_std_s=pred_pre_std,
        actual_remaining_pre_pit_time_s=actual_pre_time,
        actual_pre_pit_error_s=actual_pre_time - pred_pre_time,
        predicted_post_pit_5lap_time_s=pred_post_5,
        actual_post_pit_5lap_time_s=actual_post_5,
    )

    # 2. EXPLICITLY LABELED SIMULATED COUNTERFACTUAL PIT-WINDOW SWEEP
    # Common random numbers across candidate pit laps for low-variance comparison!
    rng = np.random.default_rng(seed)
    theta_draws = rng.multivariate_normal(mean_vec, cov_mat, size=n_mc)  # (n_mc, 2)
    alpha_draws = theta_draws[:, 0]
    beta_old_draws = np.clip(theta_draws[:, 1], -0.05, 0.35)
    beta_new_draws = np.clip(rng.normal(new_slope_m, np.sqrt(new_slope_v), size=n_mc), -0.05, 0.35)

    pit_lane_base = priors.pit_lane_median_by_circuit.get(
        race.circuit, priors.pit_lane_global_median
    )
    pit_loss_draws = (
        pit_lane_base
        + priors.out_lap_penalty_s
        + rng.normal(
            0.0, np.sqrt(priors.pit_stop_std**2 + 0.5 * priors.out_lap_penalty_std**2), size=n_mc
        )
    )

    # Causal traffic snapshot at decision_lap: collect other cars' latest finish_ts
    # to approximate whether pitting on lap p drops the car into a slower midfield pack.
    latest_by_driver: dict[int, float] = {}
    for lp in race.laps:
        if lp.finish_ts <= cutoff_ts and lp.driver_number != driver_number:
            latest_by_driver[lp.driver_number] = lp.finish_ts
    gaps_behind_me = [
        other_ts - cutoff_ts
        for other_ts in latest_by_driver.values()
        if 0.0 < (other_ts - cutoff_ts) < 40.0
    ]

    # Sample SC/VSC occurrence laps over [decision_lap+1 .. window_end_lap]
    n_window_laps = window_end_lap - decision_lap
    sc_lap_draws = rng.random((n_mc, n_window_laps)) < (
        priors.sc_hazard_per_lap + priors.vsc_hazard_per_lap
    )
    lap_noise = rng.normal(0.0, np.sqrt(priors.obs_var), size=(n_mc, n_window_laps))

    def simulate_pit_lap(
        pit_lap: int, sc_discount_enabled: bool = True, comp_shift_override: float | None = None
    ) -> tuple[np.ndarray, float, float]:
        c_shift = comp_shift if comp_shift_override is None else comp_shift_override
        total = np.zeros(n_mc, dtype=float)
        got_sc = np.zeros(n_mc, dtype=bool)

        # Estimate causal rejoin traffic risk: if pitting drops car within 2.5s
        # behind a car currently pit_lane_base seconds behind us, expect ~1.5 laps penalty.
        rejoin_gap_target = pit_lane_base + priors.out_lap_penalty_s
        close_cars = sum(
            1 for g in gaps_behind_me if (rejoin_gap_target - 3.0) <= g <= (rejoin_gap_target + 1.5)
        )
        # Slight shift in pack position as pit_lap increases
        rejoin_pen_mean = 0.45 * min(close_cars, 3)

        for idx, ln in enumerate(range(decision_lap + 1, window_end_lap + 1)):
            fuel_term = priors.fuel_burn_s_per_lap * float(ln)
            if ln <= pit_lap:
                age = dec_lap_rec.tyre_age + (ln - decision_lap)
                lap_t = alpha_draws + beta_old_draws * float(age) - fuel_term + lap_noise[:, idx]
                if ln == pit_lap:
                    # Pit stop occurs at end of pit_lap; SC/VSC gives ~42% pit-loss discount
                    sc_here = (
                        sc_lap_draws[:, idx] if sc_discount_enabled else np.zeros(n_mc, dtype=bool)
                    )
                    got_sc |= sc_here
                    stop_cost = np.where(sc_here, pit_loss_draws * 0.58, pit_loss_draws)
                    lap_t = lap_t + stop_cost
            else:
                new_age = ln - pit_lap - 1
                lap_t = (
                    (alpha_draws + c_shift)
                    + beta_new_draws * float(new_age)
                    - fuel_term
                    + lap_noise[:, idx]
                )
                if new_age in (1, 2) and rejoin_pen_mean > 0:
                    lap_t = lap_t + (rejoin_pen_mean / 2.0)
            total += lap_t
        return total, float(np.mean(got_sc)), rejoin_pen_mean

    actual_sim_times, _, _ = simulate_pit_lap(actual_pit_lap)
    sweep: list[CounterfactualPitOption] = []
    for off in candidate_offsets:
        cand_lap = actual_pit_lap + off
        if cand_lap <= decision_lap or cand_lap >= window_end_lap - 2:
            continue
        sim_t, sc_prob, rejoin_pen = simulate_pit_lap(cand_lap)
        label = (
            "ACTUAL_PIT_LAP_SIMULATED" if cand_lap == actual_pit_lap else "SIMULATED_COUNTERFACTUAL"
        )
        sweep.append(
            CounterfactualPitOption(
                candidate_pit_lap=cand_lap,
                label=label,
                expected_window_time_s=float(np.mean(sim_t)),
                std_window_time_s=float(np.std(sim_t)),
                p10_window_time_s=float(np.percentile(sim_t, 10)),
                p90_window_time_s=float(np.percentile(sim_t, 90)),
                prob_faster_than_actual_lap=float(np.mean(sim_t < actual_sim_times)),
                prob_sc_discount=sc_prob,
                expected_traffic_rejoin_penalty_s=rejoin_pen,
            )
        )

    # Sensitivity decomposition: how much does the optimal simulated pit lap shift if we perturb
    # (a) compound pace offset by +/- 0.25s, or (b) disable SC hazard?
    sim_early, _, _ = simulate_pit_lap(max(decision_lap + 1, actual_pit_lap - 2))
    sim_late, _, _ = simulate_pit_lap(min(window_end_lap - 3, actual_pit_lap + 3))
    sim_early_plus_comp, _, _ = simulate_pit_lap(
        max(decision_lap + 1, actual_pit_lap - 2), comp_shift_override=comp_shift + 0.25
    )
    sim_late_plus_comp, _, _ = simulate_pit_lap(
        min(window_end_lap - 3, actual_pit_lap + 3), comp_shift_override=comp_shift + 0.25
    )
    sensitivity = {
        "early_minus_late_baseline_s": float(np.mean(sim_early - sim_late)),
        "early_minus_late_if_new_tyre_0.25s_slower_s": float(
            np.mean(sim_early_plus_comp - sim_late_plus_comp)
        ),
        "compound_offset_swing_s": float(
            np.mean(sim_early_plus_comp - sim_late_plus_comp) - np.mean(sim_early - sim_late)
        ),
        "old_tyre_deg_posterior_sd_s_per_lap": float(np.sqrt(cov_mat[1, 1])),
        "new_tyre_deg_pooled_sd_s_per_lap": float(np.sqrt(new_slope_v)),
    }

    return ReplayCaseStudy(
        year=race.spec.year,
        circuit=race.spec.circuit,
        session_key=race.spec.session_key,
        driver_code=dec_lap_rec.driver_code,
        driver_number=driver_number,
        decision_lap=decision_lap,
        actual_pit_lap=actual_pit_lap,
        horizon_end_lap=window_end_lap,
        causal_slope_mean=float(mean_vec[1]),
        causal_slope_std=float(np.sqrt(cov_mat[1, 1])),
        pooled_new_compound_slope_mean=new_slope_m,
        pooled_new_compound_slope_std=float(np.sqrt(new_slope_v)),
        actual_evaluation=actual_eval,
        counterfactual_sweep=sweep,
        sensitivity_notes=sensitivity,
    )
