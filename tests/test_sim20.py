"""Coupled 20-car Monte Carlo tests: causality, CRN, blocking, penalties, and contracts."""

from __future__ import annotations

import itertools
import math
from dataclasses import replace
from datetime import UTC
from pathlib import Path

import numpy as np
import pytest
from pydantic import ValidationError

from f1_core.core.types import LapRecord, PitStopRecord, RaceData, RaceSpec
from f1_core.models.pace_bayes import PriorParams
from f1_core.sim.sim20 import (
    JointStrategyOption,
    SimCarInitialState,
    SimInitialGrid,
    SimModelBundle,
    SimRolloutSummary,
    TargetPitAction,
    _fallback_overtake,
    build_sim_grid_at_lap,
    simulate_20car_rollouts,
    simulate_undercut_pair_probability,
    sweep_joint_strategy_grid,
    sweep_pit_window_regret,
)
from f1_core.sim.undercut import evaluate_undercut_benchmark


def _dummy_priors() -> PriorParams:
    return PriorParams(
        fuel_burn_s_per_lap=0.06,
        dirty_air_amp_s=0.45,
        dirty_air_tau_s=1.6,
        dirty_air_decay_rho=0.80,
        track_temp_coef=0.01,
        obs_var=0.09,
        traffic_obs_var_extra=0.12,
        drift_var_per_lap=0.02,
        between_car_slope_var=0.001,
        forgetting_lambda=0.95,
        global_compound_slope_mean={"SOFT": 0.11, "MEDIUM": 0.07, "HARD": 0.04},
        global_compound_slope_var={"SOFT": 0.002, "MEDIUM": 0.0015, "HARD": 0.001},
        circuit_compound_slope_mean={},
        circuit_compound_slope_var={},
        compound_pace_offset_vs_medium={"SOFT": -0.35, "MEDIUM": 0.0, "HARD": 0.35},
        b0_horizon_std={1: 0.6, 3: 0.8, 5: 1.0, 10: 1.4},
        b1_horizon_std={1: 0.55, 3: 0.75, 5: 0.95, 10: 1.3},
        pit_lane_median_by_circuit={"TestCircuit": 22.0},
        pit_lane_global_median=22.0,
        pit_stop_std=0.6,
        out_lap_penalty_s=1.8,
        out_lap_penalty_std=0.6,
        sc_hazard_per_lap=0.015,
        vsc_hazard_per_lap=0.015,
    )


def _build_synthetic_race(
    session_key: int = 9101,
    split: str = "holdout_2025",
    total_laps: int = 24,
    pit_plan: dict[int, tuple[int, str]] | None = None,
) -> RaceData:
    spec = RaceSpec(
        session_key=session_key,
        year=2025 if split != "train_2024" else 2024,
        circuit="TestCircuit",
        date="2025-05-10",
        split="train_2024" if split == "train_2024" else "holdout_2025",
    )
    plan = pit_plan if pit_plan is not None else {1: (14, "HARD"), 2: (12, "HARD")}
    drivers: list[tuple[int, str, str, str, float, float]] = [
        (1, "DRV1", "TeamA", "MEDIUM", 1000.0, 90.0),
        (2, "DRV2", "TeamA", "MEDIUM", 1001.4, 90.05),
        (3, "DRV3", "TeamB", "SOFT", 1002.8, 90.20),
        (4, "DRV4", "TeamB", "SOFT", 1004.2, 90.35),
        (5, "DRV5", "TeamC", "HARD", 1006.0, 90.55),
        (6, "DRV6", "TeamC", "HARD", 1007.5, 90.70),
    ]
    laps: list[LapRecord] = []
    pits: list[PitStopRecord] = []
    clock = {dn: t0 for dn, _, _, _, t0, _ in drivers}

    for ln in range(1, total_laps + 1):
        lap_entries: list[tuple[float, LapRecord]] = []
        for dn, code, team, start_comp, _, base_alpha in drivers:
            pit_info = plan.get(dn)
            is_pit_in = pit_info is not None and ln == pit_info[0]
            is_pit_out = pit_info is not None and ln == pit_info[0] + 1
            if pit_info is not None and ln > pit_info[0]:
                stint_num = 2
                comp = pit_info[1]
                stint_lap = ln - pit_info[0]
                tyre_age = stint_lap - 1
            else:
                stint_num = 1
                comp = start_comp
                stint_lap = ln
                tyre_age = ln - 1

            dur = base_alpha - 0.06 * ln + 0.065 * tyre_age
            if is_pit_in:
                dur += 19.5
            elif is_pit_out:
                dur += 2.5

            start_ts = clock[dn]
            finish_ts = start_ts + dur
            clock[dn] = finish_ts

            if pit_info is not None and ln == pit_info[0]:
                pits.append(
                    PitStopRecord(
                        session_key=session_key,
                        year=spec.year,
                        circuit=spec.circuit,
                        driver_number=dn,
                        driver_code=code,
                        lap_number=ln,
                        pit_ts=finish_ts - 16.0,
                        lane_duration=22.0,
                        stop_duration=2.5,
                        is_neutralized=False,
                        compound_before=start_comp,
                        compound_after=pit_info[1],
                        tyre_age_before=tyre_age,
                    )
                )

            lap_entries.append(
                (
                    finish_ts,
                    LapRecord(
                        session_key=session_key,
                        year=spec.year,
                        circuit=spec.circuit,
                        driver_number=dn,
                        driver_code=code,
                        team_name=team,
                        lap_number=ln,
                        start_ts=start_ts,
                        finish_ts=finish_ts,
                        lap_duration=dur,
                        stint_number=stint_num,
                        compound=comp,
                        stint_lap=stint_lap,
                        tyre_age=tyre_age,
                        is_pit_in=is_pit_in,
                        is_pit_out=is_pit_out,
                        is_neutralized=False,
                        is_clean=ln >= 2 and not is_pit_in and not is_pit_out,
                        gap_ahead_start=30.0,
                        gap_ahead_finish=30.0,
                        track_temp=35.0,
                        air_temp=24.0,
                        rainfall=0,
                        race_position_finish=1,
                        st_speed=318.0 - 0.8 * dn,
                    ),
                )
            )
        lap_entries.sort(key=lambda item: (item[0], item[1].driver_number))
        for pos, (fin_ts, lp) in enumerate(lap_entries, start=1):
            gap_fin = 30.0 if pos == 1 else min(30.0, max(0.0, fin_ts - lap_entries[pos - 2][0]))
            laps.append(
                replace(
                    lp,
                    race_position_finish=pos,
                    gap_ahead_start=gap_fin,
                    gap_ahead_finish=gap_fin,
                )
            )

    laps.sort(key=lambda lp: (lp.finish_ts, lp.driver_number))
    pits.sort(key=lambda p: p.pit_ts)
    return RaceData(spec=spec, total_laps=total_laps, laps=laps, pits=pits)


def _sample_grid(
    *,
    circuit_overtake_rate: float = 0.08,
    car1_penalty_s: float = 0.0,
    car1_alpha: float = 90.0,
    car2_alpha: float = 90.1,
) -> SimInitialGrid:
    cars = [
        SimCarInitialState(
            driver_number=1,
            driver_code="CAR1",
            team_name="TeamA",
            lap_number=10,
            cum_time_s=0.0,
            compound="MEDIUM",
            tyre_age=10,
            stint_number=1,
            stops_completed=0,
            used_soft=False,
            used_medium=True,
            used_hard=False,
            start_compound="MEDIUM",
            alpha_mean=car1_alpha,
            alpha_std=0.2,
            beta_mean=0.07,
            beta_std=0.015,
            alpha_beta_cov=-0.001,
            unserved_penalty_s=car1_penalty_s,
        ),
        SimCarInitialState(
            driver_number=2,
            driver_code="CAR2",
            team_name="TeamB",
            lap_number=10,
            cum_time_s=0.6,
            compound="MEDIUM",
            tyre_age=10,
            stint_number=1,
            stops_completed=0,
            used_soft=False,
            used_medium=True,
            used_hard=False,
            start_compound="MEDIUM",
            alpha_mean=car2_alpha,
            alpha_std=0.2,
            beta_mean=0.07,
            beta_std=0.015,
            alpha_beta_cov=-0.001,
            unserved_penalty_s=0.0,
        ),
        SimCarInitialState(
            driver_number=3,
            driver_code="CAR3",
            team_name="TeamC",
            lap_number=10,
            cum_time_s=3.5,
            compound="HARD",
            tyre_age=10,
            stint_number=1,
            stops_completed=0,
            used_soft=False,
            used_medium=False,
            used_hard=True,
            start_compound="HARD",
            alpha_mean=90.5,
            alpha_std=0.2,
            beta_mean=0.05,
            beta_std=0.015,
            alpha_beta_cov=-0.001,
            unserved_penalty_s=0.0,
        ),
    ]
    return SimInitialGrid(
        session_key=9901,
        year=2025,
        circuit="TestCircuit",
        decision_lap=10,
        total_laps=35,
        track_temp=34.0,
        rainfall=0,
        circuit_overtake_rate=circuit_overtake_rate,
        circuit_sc_rate=0.02,
        pit_lane_loss_s=22.0,
        out_lap_penalty_s=1.8,
        pit_stop_std_s=0.5,
        out_lap_penalty_std_s=0.4,
        fuel_burn_s_per_lap=0.06,
        obs_std_s=0.25,
        sc_base_per_lap=0.02,
        compound_offset_vs_medium={"SOFT": -0.35, "MEDIUM": 0.0, "HARD": 0.35},
        pooled_compound_slope_mean={"SOFT": 0.11, "MEDIUM": 0.07, "HARD": 0.04},
        pooled_compound_slope_std={"SOFT": 0.02, "MEDIUM": 0.02, "HARD": 0.02},
        cars=cars,
    )


def test_build_sim_grid_strictly_causal_under_future_mutation() -> None:
    """Mutating any laps or pit stops after decision_lap cutoff leaves SimInitialGrid identical."""
    priors = _dummy_priors()
    race_orig = _build_synthetic_race(session_key=9101, total_laps=24)
    decision_lap = 10
    cutoff_ts = next(
        lp.finish_ts
        for lp in race_orig.laps
        if lp.driver_number == 1 and lp.lap_number == decision_lap
    )

    mut_laps = [
        (
            replace(
                lp,
                lap_duration=lp.lap_duration + 18.0,
                finish_ts=lp.finish_ts + 18.0,
                track_temp=60.0,
                rainfall=1,
                compound="WET",
            )
            if lp.finish_ts > cutoff_ts
            else lp
        )
        for lp in race_orig.laps
    ]
    race_mut = RaceData(
        spec=race_orig.spec,
        total_laps=race_orig.total_laps,
        laps=mut_laps,
        pits=[p for p in race_orig.pits if p.pit_ts + p.lane_duration <= cutoff_ts],
    )

    grid_orig = build_sim_grid_at_lap(race_orig, priors, decision_lap=decision_lap, target_driver=1)
    grid_mut = build_sim_grid_at_lap(race_mut, priors, decision_lap=decision_lap, target_driver=1)
    assert grid_orig == grid_mut
    assert len(grid_orig.cars) == 6
    assert grid_orig.cars[0].driver_number == 1


def test_sim20_conservation_crn_determinism_and_pydantic_contracts() -> None:
    """Same seed yields bit-identical summaries, valid probability simplex, and rejects NaNs."""
    grid = _sample_grid()
    action = TargetPitAction(
        driver_number=1, pit_lap=16, next_compound="HARD", label="ACTUAL_PIT_LAP_SIMULATED"
    )
    res_a = simulate_20car_rollouts(grid, action, n_rollouts=200, seed=77)
    res_b = simulate_20car_rollouts(grid, action, n_rollouts=200, seed=77)

    assert res_a.model_dump(exclude={"runtime_ms"}) == res_b.model_dump(exclude={"runtime_ms"})
    assert sum(res_a.finish_pos_probs.values()) == pytest.approx(1.0, abs=1e-9)
    assert 1.0 <= res_a.p10_finish_pos <= res_a.p50_finish_pos <= res_a.p90_finish_pos <= 3.0
    assert 0.0 <= res_a.expected_points <= 25.0

    with pytest.raises(ValidationError):
        SimRolloutSummary.model_validate(
            {**res_a.model_dump(), "finish_pos_probs": {1: 0.4, 2: 0.2}}
        )
    with pytest.raises(ValidationError):
        SimRolloutSummary.model_validate({**res_a.model_dump(), "expected_points": math.nan})
    with pytest.raises(ValidationError):
        SimCarInitialState.model_validate({**grid.cars[0].model_dump(), "unexpected": 1})


def test_unserved_penalty_and_traffic_blocking_affect_finishing_outcomes() -> None:
    """Unserved time penalties slow the penalized car and low pass-rate tracks create delay."""
    grid_clean = _sample_grid(car1_penalty_s=0.0)
    grid_pen = _sample_grid(car1_penalty_s=10.0)
    action = TargetPitAction(driver_number=1, pit_lap=15, next_compound="HARD")

    res_clean = simulate_20car_rollouts(grid_clean, action, n_rollouts=300, seed=19)
    res_pen = simulate_20car_rollouts(grid_pen, action, n_rollouts=300, seed=19)
    assert res_pen.expected_finish_pos > res_clean.expected_finish_pos
    assert res_pen.expected_gap_to_winner_s > res_clean.expected_gap_to_winner_s + 2.0

    # Fast car 2 starting 0.6s behind slow car 1 on a Monaco-like track must suffer traffic delay.
    grid_monaco = _sample_grid(circuit_overtake_rate=0.005, car1_alpha=92.5, car2_alpha=90.0)
    grid_open = _sample_grid(circuit_overtake_rate=0.55, car1_alpha=92.5, car2_alpha=90.0)
    stay_c2 = TargetPitAction(driver_number=2, pit_lap=None, next_compound=None)
    res_monaco = simulate_20car_rollouts(
        grid_monaco, stay_c2, horizon_end_lap=18, n_rollouts=300, seed=19
    )
    res_open = simulate_20car_rollouts(
        grid_open, stay_c2, horizon_end_lap=18, n_rollouts=300, seed=19
    )
    assert res_monaco.expected_traffic_delay_s > res_open.expected_traffic_delay_s + 0.5


def test_pit_window_regret_curve_and_sensitivity_decomposition() -> None:
    """Regret curve pins zero regret at best_pit_lap and produces 5 sensitivity perturbations."""
    grid = _sample_grid()
    curve = sweep_pit_window_regret(
        grid,
        driver_number=1,
        candidate_pit_laps=[13, 15, 17, 19],
        next_compound="HARD",
        actual_pit_lap=15,
        n_rollouts=150,
        seed=42,
        include_sensitivity=True,
    )
    assert len(curve.options) == 4
    assert min(curve.regret_points_by_option) == pytest.approx(0.0)
    assert all(r >= 0.0 for r in curve.regret_points_by_option)
    actual_i = next(i for i, o in enumerate(curve.options) if o.candidate_pit_lap == 15)
    assert curve.prob_better_pos_than_actual_by_option[actual_i] == 0.0
    assert len(curve.sensitivity) == 5

    # Undercut pair probability returns valid probability in [0, 1].
    p_uc, gap_uc = simulate_undercut_pair_probability(
        grid,
        driver_b=2,
        driver_a=1,
        pit_lap_b=12,
        pit_lap_a=14,
        comp_b_new="HARD",
        n_rollouts=100,
        seed=11,
    )
    assert 0.0 <= p_uc <= 1.0
    assert math.isfinite(gap_uc)


def test_evaluate_undercut_benchmark_runs_end_to_end_on_synthetic_races() -> None:
    """evaluate_undercut_benchmark compares UB0, UM1, and UM2_Sim20Coupled across regimes."""
    priors = _dummy_priors()
    train_races = [
        _build_synthetic_race(
            session_key=9201 + i,
            split="train_2024",
            total_laps=24,
            pit_plan={
                1: (13, "HARD"),
                2: (11, "HARD"),
                3: (12, "MEDIUM"),
                4: (10, "HARD"),
                5: (15, "MEDIUM"),
                6: (13, "MEDIUM"),
            },
        )
        for i in range(3)
    ]
    eval_races = [
        _build_synthetic_race(
            session_key=9301,
            split="holdout_2025",
            total_laps=24,
            pit_plan={1: (13, "HARD"), 2: (11, "HARD"), 3: (12, "MEDIUM"), 4: (10, "HARD")},
        )
    ]
    report = evaluate_undercut_benchmark(
        train_races,
        {"holdout_2025": eval_races},
        priors,
        sim_models=SimModelBundle(),
        sim_rollouts=50,
    )
    assert isinstance(report["n_train"], int)
    assert report["n_train"] >= 5
    splits = report["splits"]
    assert isinstance(splits, dict)
    holdout = splits["holdout_2025"]
    overall = holdout["overall"]
    assert overall["n"] >= 2
    assert set(overall["models"]) == {
        "BaseRate",
        "UB0_LogisticPreGap",
        "UM1_CausalPhysicsRaw",
        "UM1_CausalPhysicsCalibrated",
        "UM2_Sim20Coupled",
    }


def test_build_sim_grid_observes_pit_event_before_outlap_finishes() -> None:
    """build_sim_grid_at_lap updates stops, compound, and gap when PitEvent finishes pre-cutoff."""
    priors = _dummy_priors()
    # Car 1 pits at lap 10; PitEvent finishes before Car 2 finishes lap 11, while Car 1 outlap
    # is still in progress.
    race = _build_synthetic_race(
        session_key=9401,
        split="holdout_2025",
        total_laps=20,
        pit_plan={1: (10, "HARD"), 2: (14, "HARD"), 3: (14, "MEDIUM"), 4: (14, "MEDIUM")},
    )
    grid = build_sim_grid_at_lap(race, priors, decision_lap=11, target_driver=2)
    car1 = next(c for c in grid.cars if c.driver_number == 1)
    assert car1.stops_completed >= 1
    assert car1.compound == "HARD"
    assert car1.last_pit_lap == 10
    assert car1.cum_time_s > 15.0


def test_sim20_fresh_tyre_reset_preserves_leader_pace_over_high_deg_midfield() -> None:
    """Leader preserves fresh-tyre pace over a high-deg midfield car on pit reset."""
    grid = SimInitialGrid(
        session_key=9402,
        year=2025,
        circuit="TestCircuit",
        decision_lap=11,
        total_laps=50,
        track_temp=34.0,
        rainfall=0,
        pit_lane_loss_s=22.0,
        out_lap_penalty_s=1.6,
        pit_stop_std_s=0.4,
        out_lap_penalty_std_s=0.4,
        fuel_burn_s_per_lap=0.06,
        obs_std_s=0.20,
        compound_offset_vs_medium={"SOFT": -0.2, "MEDIUM": 0.0, "HARD": 0.2},
        pooled_compound_slope_mean={"SOFT": 0.14, "MEDIUM": 0.07, "HARD": 0.04},
        pooled_compound_slope_std={"SOFT": 0.03, "MEDIUM": 0.03, "HARD": 0.02},
        cars=[
            SimCarInitialState(
                driver_number=1,
                driver_code="LDR",
                team_name="TeamA",
                lap_number=11,
                cum_time_s=0.0,
                compound="SOFT",
                tyre_age=13,
                stint_number=1,
                stops_completed=0,
                used_soft=True,
                used_medium=False,
                used_hard=False,
                start_compound="SOFT",
                # Current pace at age 13: 97.2 + 0.17 * 13 = 99.41s (faster!).
                alpha_mean=97.2,
                alpha_std=0.45,
                beta_mean=0.17,
                beta_std=0.04,
                alpha_beta_cov=-0.015,
                unserved_penalty_s=0.0,
            ),
            SimCarInitialState(
                driver_number=2,
                driver_code="MID",
                team_name="TeamB",
                lap_number=11,
                cum_time_s=14.0,
                compound="SOFT",
                tyre_age=13,
                stint_number=1,
                stops_completed=0,
                used_soft=True,
                used_medium=False,
                used_hard=False,
                start_compound="SOFT",
                # Same nominal alpha_mean=97.0, but current pace at age 13 is 97.0+0.25*13=100.25s!
                alpha_mean=97.0,
                alpha_std=0.45,
                beta_mean=0.25,
                beta_std=0.04,
                alpha_beta_cov=-0.015,
                unserved_penalty_s=0.0,
            ),
        ],
    )
    res = simulate_20car_rollouts(
        grid,
        TargetPitAction(driver_number=1, pit_lap=14, next_compound="HARD"),
        extra_forced_actions={2: (14, "HARD")},
        n_rollouts=200,
        seed=42,
    )
    assert res.expected_finish_pos < 1.15


def test_sim20_wet_to_dry_transition_does_not_penalize_slicks_on_drying_track() -> None:
    """Switching INTERMEDIATE -> MEDIUM on a drying track beats staying out on old inters."""
    grid = SimInitialGrid(
        session_key=9403,
        year=2025,
        circuit="TestWetCircuit",
        decision_lap=39,
        total_laps=52,
        track_temp=24.0,
        rainfall=0,
        pit_lane_loss_s=22.0,
        out_lap_penalty_s=1.8,
        pit_stop_std_s=0.4,
        out_lap_penalty_std_s=0.4,
        fuel_burn_s_per_lap=0.06,
        obs_std_s=0.25,
        wet_to_dry_pace_gain_s=-5.5,
        compound_offset_vs_medium={"SOFT": -0.2, "MEDIUM": 0.0, "HARD": 0.2},
        pooled_compound_slope_mean={"SOFT": 0.08, "MEDIUM": 0.06, "HARD": 0.04},
        pooled_compound_slope_std={"SOFT": 0.02, "MEDIUM": 0.02, "HARD": 0.02},
        cars=[
            SimCarInitialState(
                driver_number=4,
                driver_code="NOR",
                team_name="TeamA",
                lap_number=39,
                cum_time_s=0.0,
                compound="INTERMEDIATE",
                tyre_age=27,
                stint_number=2,
                stops_completed=1,
                used_soft=False,
                used_medium=False,
                used_hard=False,
                start_compound="INTERMEDIATE",
                alpha_mean=106.5,
                alpha_std=0.45,
                beta_mean=-0.15,
                beta_std=0.02,
                alpha_beta_cov=-0.008,
                unserved_penalty_s=0.0,
            ),
            SimCarInitialState(
                driver_number=27,
                driver_code="HUL",
                team_name="TeamB",
                lap_number=39,
                cum_time_s=30.0,
                compound="INTERMEDIATE",
                tyre_age=28,
                stint_number=2,
                stops_completed=1,
                used_soft=False,
                used_medium=False,
                used_hard=False,
                start_compound="INTERMEDIATE",
                alpha_mean=107.0,
                alpha_std=0.45,
                beta_mean=-0.13,
                beta_std=0.02,
                alpha_beta_cov=-0.008,
                unserved_penalty_s=0.0,
            ),
        ],
    )
    curve = sweep_pit_window_regret(
        grid,
        driver_number=4,
        candidate_pit_laps=[40, 42, 44, 46],
        next_compound="MEDIUM",
        actual_pit_lap=44,
        n_rollouts=200,
        seed=42,
        include_sensitivity=False,
    )
    opt_44 = next(o for o in curve.options if o.candidate_pit_lap == 44)
    assert opt_44.expected_finish_pos < 1.25


def test_joint_1stop_vs_2stop_grid_respects_fia_rules_and_crn() -> None:
    """Joint multi-stop grid compares legal 1-stop and 2-stop plans deterministically under CRN."""
    base_grid = _sample_grid()
    long_grid = base_grid.model_copy(
        update={
            "total_laps": 55,
            "decision_lap": 12,
            "cars": [
                car.model_copy(
                    update={
                        "lap_number": 12,
                        "compound": "MEDIUM",
                        "start_compound": "MEDIUM",
                        "used_medium": True,
                        "used_soft": False,
                        "used_hard": False,
                    }
                )
                for car in base_grid.cars
            ],
        }
    )
    opts = sweep_joint_strategy_grid(
        long_grid,
        driver_number=1,
        stop1_laps=[15, 22],
        stop1_compounds=["MEDIUM", "HARD"],
        stop2_laps=[34, 40],
        stop2_compounds=["MEDIUM", "HARD"],
        n_rollouts=100,
        seed=77,
        top_k=12,
    )
    assert all(isinstance(o, JointStrategyOption) for o in opts)
    assert len(opts) > 0
    # 1-stop on MEDIUM only (when started on MEDIUM) violates FIA 2-compound rule and is excluded.
    assert not any(o.stop2_lap is None and o.stop1_compound == "MEDIUM" for o in opts)
    # 2-stop MEDIUM -> MEDIUM is also illegal when started on MEDIUM.
    assert not any(
        o.stop2_lap is not None and o.stop1_compound == "MEDIUM" and o.stop2_compound == "MEDIUM"
        for o in opts
    )
    # Must contain both legal 1-stop (HARD) and 2-stop plans.
    assert any(o.stop2_lap is None and o.stop1_compound == "HARD" for o in opts)
    assert any(o.stop2_lap is not None for o in opts)
    # Sorted descending by expected_points (ties broken by lower expected_finish_pos).
    for a, b in itertools.pairwise(opts):
        assert (a.expected_points, -a.expected_finish_pos) >= (
            b.expected_points,
            -b.expected_finish_pos,
        )
    # Common Random Numbers repeatability.
    opts_repeat = sweep_joint_strategy_grid(
        long_grid,
        driver_number=1,
        stop1_laps=[15, 22],
        stop1_compounds=["MEDIUM", "HARD"],
        stop2_laps=[34, 40],
        stop2_compounds=["MEDIUM", "HARD"],
        n_rollouts=100,
        seed=77,
        top_k=12,
    )
    assert opts == opts_repeat


def test_tyre_age_delta_sign_wet_exemption_and_no_alpha_outlier() -> None:
    """Defender-older tyre_age_delta > 0 boosts pass prob, wet exempts dry rule, SC bounded."""
    p_older_def, _ = _fallback_overtake(
        gap_start=np.array([0.8]),
        pace_delta=np.array([0.2]),
        tyre_age_delta=np.array([12.0]),
        circuit_rate=0.10,
        in_drs_train=np.array([0.0]),
    )
    p_fresher_def, _ = _fallback_overtake(
        gap_start=np.array([0.8]),
        pace_delta=np.array([0.2]),
        tyre_age_delta=np.array([-12.0]),
        circuit_rate=0.10,
        in_drs_train=np.array([0.0]),
    )
    assert float(p_older_def[0]) > float(p_fresher_def[0])

    base_grid = _sample_grid()
    wet_hist_grid = base_grid.model_copy(
        update={
            "total_laps": 45,
            "decision_lap": 15,
            "rainfall": 0,
            "cars": [
                car.model_copy(
                    update={
                        "lap_number": 15,
                        "compound": "MEDIUM",
                        "used_medium": True,
                        "used_wet_ever": True,
                    }
                )
                for car in base_grid.cars
            ],
        }
    )
    wet_opts = sweep_joint_strategy_grid(
        wet_hist_grid,
        driver_number=1,
        stop1_laps=[25],
        stop1_compounds=["MEDIUM"],
        n_rollouts=60,
        seed=7,
    )
    assert any(o.stop1_compound == "MEDIUM" and o.stop2_lap is None for o in wet_opts)

    race = _build_synthetic_race(session_key=9210, total_laps=20, pit_plan={})
    # Replace car 6's laps with slow SC-neutralized laps (is_clean=False) so it has no posterior.
    patched_laps = [
        (
            replace(lp, lap_duration=135.0, is_clean=False, is_neutralized=True)
            if lp.driver_number == 6
            else lp
        )
        for lp in race.laps
    ]
    patched_race = RaceData(
        spec=race.spec, total_laps=race.total_laps, laps=patched_laps, pits=race.pits
    )
    grid = build_sim_grid_at_lap(patched_race, _dummy_priors(), decision_lap=10, target_driver=1)
    alphas = [c.alpha_mean for c in grid.cars]
    med_a = float(np.median(alphas))
    assert max(abs(a - med_a) for a in alphas) <= 8.5


def test_completed_precutoff_sc_clears_is_neutralized_now(tmp_path: Path) -> None:
    """Regression test for grid.py:305 flag/current positional mixup."""
    race = _build_synthetic_race(session_key=9211, total_laps=45, pit_plan={})
    rdir = tmp_path / f"{race.spec.year}_{race.spec.session_key}_{race.spec.circuit}"
    rdir.mkdir(parents=True)
    # Place a completed SC window around lap 12 so the track is green by lap 18.
    rc_payload = [
        {
            "date": "2025-07-06T14:15:00+00:00",
            "category": "SafetyCar",
            "flag": None,
            "message": "SAFETY CAR DEPLOYED",
            "lap_number": 10,
        },
        {
            "date": "2025-07-06T14:20:00+00:00",
            "category": "Flag",
            "flag": "GREEN",
            "message": "TRACK CLEAR",
            "lap_number": 13,
        },
    ]
    # Ensure race_control dates fall before decision_lap 18 cutoff_ts
    cut_ts = max(lp.finish_ts for lp in race.laps if lp.lap_number == 18)
    import json as _json
    from datetime import datetime

    rc_payload[0]["date"] = datetime.fromtimestamp(cut_ts - 400.0, tz=UTC).isoformat()
    rc_payload[1]["date"] = datetime.fromtimestamp(cut_ts - 150.0, tz=UTC).isoformat()
    (rdir / "race_control.json").write_text(_json.dumps(rc_payload), encoding="utf-8")

    grid = build_sim_grid_at_lap(
        race,
        _dummy_priors(),
        decision_lap=18,
        target_driver=1,
        data_dir=tmp_path,
    )
    assert grid.is_neutralized_now is False


def test_dry_single_compound_receives_fia_penalty_in_sim20() -> None:
    """Finishing a dry race without using two dry compounds triggers FIA 30s penalty."""
    grid = _sample_grid()
    illegal = simulate_20car_rollouts(
        grid,
        TargetPitAction(driver_number=1, pit_lap=15, next_compound="MEDIUM"),
        n_rollouts=100,
        seed=42,
    )
    legal = simulate_20car_rollouts(
        grid,
        TargetPitAction(driver_number=1, pit_lap=15, next_compound="HARD"),
        n_rollouts=100,
        seed=42,
    )
    assert illegal.expected_gap_to_winner_s > legal.expected_gap_to_winner_s + 10.0
    assert illegal.expected_finish_pos > legal.expected_finish_pos + 1.0
    assert illegal.expected_points < legal.expected_points - 5.0
