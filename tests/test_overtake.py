"""Causal battle extraction, DRS-train detection, and overtaking model tests."""

from __future__ import annotations

import math
from dataclasses import replace

import numpy as np
import pytest
from pydantic import ValidationError

from f1_core.core.types import LapRecord, RaceData, RaceSpec
from f1_core.models.overtake import (
    BATTLE_FEATURE_NAMES,
    BattleFeatures,
    BattleObservation,
    OvertakeModelBundle,
    OvertakePrediction,
    extract_battle_observations,
    fit_circuit_overtake_rates,
    fit_loro_circuit_overtake_rates,
)
from f1_core.models.pace_bayes import PriorParams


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
        global_compound_slope_mean={"SOFT": 0.09, "MEDIUM": 0.06, "HARD": 0.04},
        global_compound_slope_var={"SOFT": 0.002, "MEDIUM": 0.0015, "HARD": 0.001},
        circuit_compound_slope_mean={},
        circuit_compound_slope_var={},
        compound_pace_offset_vs_medium={"SOFT": -0.35, "MEDIUM": 0.0, "HARD": 0.35},
        b0_horizon_std={1: 0.6, 3: 0.8, 5: 1.0, 10: 1.4},
        b1_horizon_std={1: 0.55, 3: 0.75, 5: 0.95, 10: 1.3},
        pit_lane_median_by_circuit={"TestCircuit": 22.0},
        pit_lane_global_median=22.0,
        pit_stop_std=0.8,
        out_lap_penalty_s=1.5,
        out_lap_penalty_std=1.0,
        sc_hazard_per_lap=0.02,
        vsc_hazard_per_lap=0.02,
    )


def _make_lap(
    *,
    session_key: int,
    driver_number: int,
    driver_code: str,
    team_name: str,
    lap_number: int,
    start_ts: float,
    lap_duration: float,
    compound: str = "MEDIUM",
    tyre_age: int | None = None,
    gap_ahead_start: float = 30.0,
    gap_ahead_finish: float = 30.0,
    track_temp: float = 35.0,
    rainfall: int = 0,
    race_position_finish: int = 1,
    st_speed: float | None = 315.0,
) -> LapRecord:
    age = lap_number - 1 if tyre_age is None else tyre_age
    return LapRecord(
        session_key=session_key,
        year=2025,
        circuit="TestCircuit",
        driver_number=driver_number,
        driver_code=driver_code,
        team_name=team_name,
        lap_number=lap_number,
        start_ts=start_ts,
        finish_ts=start_ts + lap_duration,
        lap_duration=lap_duration,
        stint_number=1,
        compound=compound,
        stint_lap=lap_number,
        tyre_age=age,
        is_pit_in=False,
        is_pit_out=False,
        is_neutralized=False,
        is_clean=lap_number >= 2,
        gap_ahead_start=gap_ahead_start,
        gap_ahead_finish=gap_ahead_finish,
        track_temp=track_temp,
        air_temp=24.0,
        rainfall=rainfall,
        race_position_finish=race_position_finish,
        st_speed=st_speed,
    )


def _build_two_car_race(session_key: int = 9901, total_laps: int = 12) -> RaceData:
    spec = RaceSpec(session_key, 2025, "TestCircuit", "2025-05-01", "holdout_2025")
    laps: list[LapRecord] = []
    t_def = 1000.0
    t_att = 1000.8

    for ln in range(1, total_laps + 1):
        dur_def = 90.0 - 0.06 * ln + 0.07 * (ln - 1)
        dur_att = 90.0 - 0.06 * ln + 0.06 * (ln - 1)
        gap_start = max(0.0, t_att - t_def)
        fin_def = t_def + dur_def
        fin_att = t_att + dur_att
        gap_fin = max(0.0, fin_att - fin_def)

        laps.append(
            _make_lap(
                session_key=session_key,
                driver_number=1,
                driver_code="DEF",
                team_name="TeamA",
                lap_number=ln,
                start_ts=t_def,
                lap_duration=dur_def,
                compound="HARD",
                gap_ahead_start=30.0,
                gap_ahead_finish=30.0,
                race_position_finish=1,
                st_speed=310.0 + 0.2 * ln,
            )
        )
        laps.append(
            _make_lap(
                session_key=session_key,
                driver_number=2,
                driver_code="ATT",
                team_name="TeamB",
                lap_number=ln,
                start_ts=t_att,
                lap_duration=dur_att,
                compound="MEDIUM",
                gap_ahead_start=gap_start,
                gap_ahead_finish=gap_fin,
                race_position_finish=2,
                st_speed=320.0 + 0.2 * ln,
            )
        )
        t_def = fin_def
        t_att = fin_att

    laps.sort(key=lambda lp: (lp.finish_ts, lp.driver_number))
    return RaceData(spec=spec, total_laps=total_laps, laps=laps)


def test_battle_features_strictly_causal_under_future_mutation() -> None:
    """Mutating lap t durations/outcomes or laps > t must leave lap t BattleFeatures identical."""
    priors = _dummy_priors()
    race_orig = _build_two_car_race(session_key=9901, total_laps=12)
    cutoff_lap = 8

    mutated_laps: list[LapRecord] = []
    for lp in race_orig.laps:
        if lp.lap_number == cutoff_lap:
            # Flip lap-t outcome and perturb lap-t telemetry (duration, finish, speed, weather).
            delta_dur = 2.5 if lp.driver_number == 1 else -1.2
            new_dur = lp.lap_duration + delta_dur
            mutated_laps.append(
                replace(
                    lp,
                    lap_duration=new_dur,
                    finish_ts=lp.start_ts + new_dur,
                    st_speed=(lp.st_speed or 310.0) + 25.0,
                    track_temp=lp.track_temp + 15.0,
                    rainfall=1,
                    gap_ahead_finish=0.05,
                )
            )
        elif lp.lap_number > cutoff_lap:
            new_dur = lp.lap_duration + 4.5
            mutated_laps.append(
                replace(
                    lp,
                    start_ts=lp.start_ts + 3.0,
                    lap_duration=new_dur,
                    finish_ts=lp.start_ts + 3.0 + new_dur,
                    st_speed=(lp.st_speed or 310.0) - 30.0,
                    track_temp=60.0,
                    rainfall=1,
                )
            )
        else:
            mutated_laps.append(lp)

    mutated_laps.sort(key=lambda lp: (lp.finish_ts, lp.driver_number))
    race_mut = RaceData(spec=race_orig.spec, total_laps=race_orig.total_laps, laps=mutated_laps)

    circ_rates = {"TestCircuit": 0.12}
    obs_orig = extract_battle_observations([race_orig], priors, circ_rates, 0.10)
    obs_mut = extract_battle_observations([race_mut], priors, circ_rates, 0.10)

    orig_at_t = [o for o in obs_orig if o.lap_number == cutoff_lap]
    mut_at_t = [o for o in obs_mut if o.lap_number == cutoff_lap]
    assert len(orig_at_t) == 1
    assert len(mut_at_t) == 1

    # Features at lap t start must be bit-identical despite mutating lap t and laps > t.
    assert orig_at_t[0].features == mut_at_t[0].features
    np.testing.assert_array_equal(orig_at_t[0].features.to_array(), mut_at_t[0].features.to_array())

    # Confirm the lap-t mutation actually changed the ground-truth outcome and delay.
    assert orig_at_t[0].overtook == 0
    assert mut_at_t[0].overtook == 1
    assert mut_at_t[0].attacker_delay_s != pytest.approx(orig_at_t[0].attacker_delay_s)


def test_drs_train_and_overtake_detection_in_three_car_battle() -> None:
    """Synthetic 3-car train verifies defender_in_drs_train, pass target, and blocked delay."""
    priors = _dummy_priors()
    spec = RaceSpec(9902, 2025, "TestCircuit", "2025-05-02", "holdout_2025")
    laps: list[LapRecord] = []

    # Laps 1..7: establish clean-air pace for Car 10 (leader), Car 20 (middle), Car 30 (trailing).
    t10, t20, t30 = 1000.0, 1000.65, 1001.40
    for ln in range(1, 8):
        dur10 = 90.0 - 0.06 * ln + 0.05 * (ln - 1)
        dur20 = 90.0 - 0.06 * ln + 0.05 * (ln - 1)
        dur30 = 89.8 - 0.06 * ln + 0.04 * (ln - 1)
        # Keep stable gaps entering lap 8 by matching lap 7 durations across the three cars.
        if ln == 7:
            dur20 = dur10
            dur30 = dur10
        laps.extend(
            [
                _make_lap(
                    session_key=9902,
                    driver_number=10,
                    driver_code="LDR",
                    team_name="Team1",
                    lap_number=ln,
                    start_ts=t10,
                    lap_duration=dur10,
                    compound="HARD",
                    tyre_age=ln + 4,
                    gap_ahead_start=30.0,
                    gap_ahead_finish=30.0,
                    race_position_finish=1,
                    st_speed=310.0,
                ),
                _make_lap(
                    session_key=9902,
                    driver_number=20,
                    driver_code="MID",
                    team_name="Team2",
                    lap_number=ln,
                    start_ts=t20,
                    lap_duration=dur20,
                    compound="MEDIUM",
                    tyre_age=ln + 2,
                    gap_ahead_start=max(0.0, t20 - t10),
                    gap_ahead_finish=max(0.0, (t20 + dur20) - (t10 + dur10)),
                    race_position_finish=2,
                    st_speed=312.0,
                ),
                _make_lap(
                    session_key=9902,
                    driver_number=30,
                    driver_code="TRL",
                    team_name="Team3",
                    lap_number=ln,
                    start_ts=t30,
                    lap_duration=dur30,
                    compound="SOFT",
                    tyre_age=ln - 1,
                    gap_ahead_start=max(0.0, t30 - t20),
                    gap_ahead_finish=max(0.0, (t30 + dur30) - (t20 + dur20)),
                    race_position_finish=3,
                    st_speed=322.0,
                ),
            ]
        )
        t10 += dur10
        t20 += dur20
        t30 += dur30

    # Lap 8 exact start timestamps: Car 10 at t0, Car 20 at t0 + 0.65 (DRS), Car 30 at t0 + 1.40.
    t0 = t10
    start10 = t0
    start20 = t0 + 0.65
    start30 = t0 + 1.40
    # Car 10 runs 89.9s (finishes t0 + 89.90)
    # Car 20 is blocked and runs 90.8s (finishes t0 + 91.45 -> stays behind Car 10, positive delay)
    # Car 30 passes Car 20 with 89.2s (finishes t0 + 90.60 < 91.45 -> overtakes Car 20!)
    laps.extend(
        [
            _make_lap(
                session_key=9902,
                driver_number=10,
                driver_code="LDR",
                team_name="Team1",
                lap_number=8,
                start_ts=start10,
                lap_duration=89.9,
                compound="HARD",
                tyre_age=12,
                gap_ahead_start=30.0,
                gap_ahead_finish=30.0,
                race_position_finish=1,
                st_speed=310.0,
            ),
            _make_lap(
                session_key=9902,
                driver_number=20,
                driver_code="MID",
                team_name="Team2",
                lap_number=8,
                start_ts=start20,
                lap_duration=90.8,
                compound="MEDIUM",
                tyre_age=10,
                gap_ahead_start=0.65,
                gap_ahead_finish=1.55,
                race_position_finish=3,
                st_speed=312.0,
            ),
            _make_lap(
                session_key=9902,
                driver_number=30,
                driver_code="TRL",
                team_name="Team3",
                lap_number=8,
                start_ts=start30,
                lap_duration=89.2,
                compound="SOFT",
                tyre_age=7,
                gap_ahead_start=0.75,
                gap_ahead_finish=0.70,
                race_position_finish=2,
                st_speed=322.0,
            ),
        ]
    )
    laps.sort(key=lambda lp: (lp.finish_ts, lp.driver_number))
    race = RaceData(spec=spec, total_laps=20, laps=laps)

    circ_rates, global_rate = fit_circuit_overtake_rates([race], max_gap_s=2.0, shrink_k=25.0)
    assert 0.0 <= global_rate <= 1.0
    assert circ_rates["TestCircuit"] == pytest.approx(global_rate)

    obs = extract_battle_observations([race], priors, circ_rates, global_rate, max_gap_s=2.0)
    lap8 = {(o.attacker_code, o.defender_code): o for o in obs if o.lap_number == 8}
    assert ("MID", "LDR") in lap8
    assert ("TRL", "MID") in lap8

    mid_vs_ldr = lap8[("MID", "LDR")]
    assert mid_vs_ldr.overtook == 0
    assert mid_vs_ldr.features.gap_start_s == pytest.approx(0.65)
    assert mid_vs_ldr.features.in_drs_range == 1.0
    assert mid_vs_ldr.features.defender_in_drs_train == 0.0
    assert mid_vs_ldr.features.defender_gap_ahead_s == pytest.approx(30.0)
    assert mid_vs_ldr.attacker_delay_s > 0.3

    trl_vs_mid = lap8[("TRL", "MID")]
    assert trl_vs_mid.overtook == 1
    assert trl_vs_mid.pair_cluster_key == "9902_30_20"
    assert trl_vs_mid.features.gap_start_s == pytest.approx(0.75)
    assert trl_vs_mid.features.in_drs_range == 1.0
    assert trl_vs_mid.features.defender_in_drs_train == 1.0
    assert trl_vs_mid.features.defender_gap_ahead_s == pytest.approx(0.65)
    assert trl_vs_mid.features.tyre_age_delta == pytest.approx(3.0)
    assert trl_vs_mid.features.compound_pace_delta_s == pytest.approx(0.35)
    assert trl_vs_mid.features.st_speed_delta_kph == pytest.approx(10.0)


def test_overtake_bundle_predict_and_pydantic_validation() -> None:
    """OvertakeModelBundle.predict returns valid OvertakePrediction and rejects bad features."""
    rng = np.random.default_rng(7)
    train_obs: list[BattleObservation] = []

    for idx in range(160):
        gap = float(rng.uniform(0.15, 1.95))
        pace_delta = float(rng.normal(0.15, 0.7))
        tyre_delta = float(rng.integers(-10, 16))
        comp_delta = float(rng.choice([-0.35, 0.0, 0.35]))
        st_delta = float(rng.normal(0.0, 6.0))
        def_gap = float(rng.uniform(0.3, 8.0))
        def_drs = 1.0 if def_gap < 1.0 else 0.0
        att_drs = 1.0 if gap < 1.0 else 0.0
        lap_frac = float(rng.uniform(0.1, 0.95))

        logit = -1.2 - 1.6 * gap + 1.8 * pace_delta + 0.06 * tyre_delta - 0.8 * def_drs
        prob = 1.0 / (1.0 + math.exp(-logit))
        overtook = int(rng.random() < prob)
        delay = float(
            max(-0.5, 0.55 * math.exp(-gap / 1.2) + 0.35 * max(pace_delta, 0.0))
            + rng.normal(0.0, 0.12)
        )

        feats = BattleFeatures(
            gap_start_s=gap,
            clean_pace_delta_s=pace_delta,
            tyre_age_delta=tyre_delta,
            compound_pace_delta_s=comp_delta,
            st_speed_delta_kph=st_delta,
            defender_in_drs_train=def_drs,
            defender_gap_ahead_s=def_gap,
            in_drs_range=att_drs,
            circuit_overtake_rate=0.14,
            lap_fraction=lap_frac,
            rainfall=0.0,
        )
        assert feats.to_array().shape == (len(BATTLE_FEATURE_NAMES),)
        train_obs.append(
            BattleObservation(
                race_label="2024_TestCircuit",
                circuit="TestCircuit",
                split="train_2024",
                lap_number=5 + (idx % 40),
                attacker_code="ATT",
                defender_code="DEF",
                pair_cluster_key=f"100_{idx % 12}_{idx % 7}",
                features=feats,
                overtook=overtook,
                attacker_delay_s=delay,
            )
        )

    bundle = OvertakeModelBundle.fit(
        train_obs, circuit_pass_rates={"TestCircuit": 0.14}, global_pass_rate=0.14
    )

    favorable = BattleFeatures(
        gap_start_s=0.30,
        clean_pace_delta_s=1.20,
        tyre_age_delta=12.0,
        compound_pace_delta_s=0.35,
        st_speed_delta_kph=8.0,
        defender_in_drs_train=0.0,
        defender_gap_ahead_s=4.5,
        in_drs_range=1.0,
        circuit_overtake_rate=0.14,
        lap_fraction=0.5,
        rainfall=0.0,
    )
    unfavorable = BattleFeatures(
        gap_start_s=1.85,
        clean_pace_delta_s=-0.80,
        tyre_age_delta=-6.0,
        compound_pace_delta_s=-0.35,
        st_speed_delta_kph=-5.0,
        defender_in_drs_train=1.0,
        defender_gap_ahead_s=0.5,
        in_drs_range=0.0,
        circuit_overtake_rate=0.14,
        lap_fraction=0.5,
        rainfall=0.0,
    )

    pred_fav = bundle.predict(favorable)
    pred_unfav = bundle.predict(unfavorable)
    assert isinstance(pred_fav, OvertakePrediction)
    assert isinstance(pred_unfav, OvertakePrediction)
    assert 0.0 <= pred_fav.pass_prob <= 1.0
    assert 0.0 <= pred_unfav.pass_prob <= 1.0
    assert math.isfinite(pred_fav.expected_blocked_delay_s)
    assert pred_fav.pass_prob > pred_unfav.pass_prob

    base_payload = favorable.model_dump()
    with pytest.raises(ValidationError):
        BattleFeatures.model_validate({**base_payload, "gap_start_s": -0.1})
    with pytest.raises(ValidationError):
        BattleFeatures.model_validate({**base_payload, "clean_pace_delta_s": math.nan})
    with pytest.raises(ValidationError):
        BattleFeatures.model_validate({**base_payload, "st_speed_delta_kph": math.inf})
    with pytest.raises(ValidationError):
        BattleFeatures.model_validate({**base_payload, "circuit_overtake_rate": 1.2})
    with pytest.raises(ValidationError):
        BattleFeatures.model_validate({**base_payload, "lap_fraction": -0.05})
    with pytest.raises(ValidationError):
        BattleFeatures.model_validate({**base_payload, "rainfall": 2.0})
    with pytest.raises(ValidationError):
        BattleFeatures.model_validate({**base_payload, "unexpected_field": 1.0})

    with pytest.raises(ValidationError):
        OvertakePrediction(pass_prob=1.5, expected_blocked_delay_s=0.3)
    with pytest.raises(ValidationError):
        OvertakePrediction(pass_prob=0.5, expected_blocked_delay_s=math.nan)
    with pytest.raises(ValidationError):
        OvertakePrediction.model_validate(
            {"pass_prob": 0.5, "expected_blocked_delay_s": 0.3, "extra_field": 1}
        )


def test_lapped_car_chronological_causality_and_loro_exclusion() -> None:
    """Cars completing earlier laps AFTER a leader starts lap t must not leak into lap-t battles."""
    priors = _dummy_priors()
    race_base = _build_two_car_race(session_key=9921, total_laps=10)
    t_leader_start_5 = next(
        lp.start_ts for lp in race_base.laps if lp.driver_number == 2 and lp.lap_number == 5
    )

    # Add a teammate lapped car (driver 3, TeamA, same team as defender) completing lap 4
    # 5 seconds AFTER the battle's attacker starts lap 5.
    late_lapped = _make_lap(
        session_key=9921,
        driver_number=3,
        driver_code="LAP",
        team_name="TeamA",
        lap_number=4,
        start_ts=t_leader_start_5 - 85.0,
        lap_duration=90.0,
        compound="HARD",
        gap_ahead_start=12.0,
        gap_ahead_finish=12.0,
        race_position_finish=3,
        st_speed=330.0,
    )
    race_with_lapped = RaceData(
        spec=race_base.spec,
        total_laps=race_base.total_laps,
        laps=[*race_base.laps, late_lapped],
    )
    race_mut_lapped = RaceData(
        spec=race_base.spec,
        total_laps=race_base.total_laps,
        laps=[*race_base.laps, replace(late_lapped, lap_duration=70.0)],
    )

    obs_a = extract_battle_observations(
        [race_with_lapped], priors, {"TestCircuit": 0.12}, 0.12, max_gap_s=2.0
    )
    obs_b = extract_battle_observations(
        [race_mut_lapped], priors, {"TestCircuit": 0.12}, 0.12, max_gap_s=2.0
    )
    lap5_a = next(o for o in obs_a if o.lap_number == 5)
    lap5_b = next(o for o in obs_b if o.lap_number == 5)
    assert lap5_a.features == lap5_b.features

    # LORO circuit overtake rates exclude the held-out race's own passes.
    race_train_a = RaceData(
        spec=RaceSpec(9931, 2023, "SameTrack", "2023-05-01", "train_2024"),
        total_laps=race_base.total_laps,
        laps=[replace(lp, circuit="SameTrack", year=2023) for lp in race_base.laps],
    )
    # Build a second race on the same track where every battle ends in an overtake.
    laps_pass: list[LapRecord] = []
    t_d, t_a = 2000.0, 2000.8
    for ln in range(1, 9):
        fin_d = t_d + 91.5
        fin_a = t_a + 90.0
        laps_pass.append(
            _make_lap(
                session_key=9932,
                driver_number=1,
                driver_code="DEF",
                team_name="TeamA",
                lap_number=ln,
                start_ts=t_d,
                lap_duration=91.5,
                compound="HARD",
                gap_ahead_start=30.0,
                gap_ahead_finish=30.0,
                race_position_finish=1,
            )
        )
        laps_pass.append(
            _make_lap(
                session_key=9932,
                driver_number=2,
                driver_code="ATT",
                team_name="TeamB",
                lap_number=ln,
                start_ts=t_a,
                lap_duration=90.0,
                compound="HARD",
                gap_ahead_start=max(0.1, t_a - t_d),
                gap_ahead_finish=max(0.0, fin_a - fin_d),
                race_position_finish=2,
            )
        )
        t_d, t_a = fin_d, fin_a
    race_train_b = RaceData(
        spec=RaceSpec(9932, 2024, "SameTrack", "2024-06-01", "train_2024"),
        total_laps=8,
        laps=[replace(lp, circuit="SameTrack", year=2024) for lp in laps_pass],
    )
    loro_rates, _, _ = fit_loro_circuit_overtake_rates(
        [race_train_a, race_train_b], max_gap_s=2.0, shrink_k=0.0
    )
    assert len(loro_rates) == 2
    assert loro_rates["2023_SameTrack"] > 0.0
    assert loro_rates["2024_SameTrack"] < loro_rates["2023_SameTrack"]
