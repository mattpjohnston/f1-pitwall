"""Deterministic unit tests and strict anti-leakage causality checks."""

from __future__ import annotations

import json
from dataclasses import replace
from datetime import UTC, datetime
from pathlib import Path

import numpy as np
import pytest

from f1_core.core.events import PitEvent, RaceControlEvent
from f1_core.core.penalties import CausalPenaltyTracker
from f1_core.core.snapshot import classify_track_status_event, compute_pit_corrected_positions
from f1_core.core.types import LapRecord, RaceSpec
from f1_core.engine import StrategyEngine
from f1_core.ingest.loader import build_event_stream, load_race
from f1_core.metrics import ScoredPoint, cluster_bootstrap_diff, ece_score, gaussian_crps
from f1_core.models.pace_bayes import (
    FuelPersistenceForecaster,
    HierarchicalOnlineForecaster,
    OnlineLocalLinearForecaster,
    PriorParams,
)
from f1_core.models.pace_hybrid import CausalFeatureStream, OnlineACI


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


def _synthetic_race_laps() -> list[LapRecord]:
    laps: list[LapRecord] = []
    # Two cars on MEDIUM: Car 1 (true deg 0.08), Car 2 (true deg 0.08, slightly ahead)
    for ln in range(2, 20):
        for dn, offset in ((2, 0.0), (1, 2.5)):
            t_start = 1000.0 + ln * 90.0 + offset
            dur = 90.0 - 0.06 * ln + 0.08 * (ln - 1) + (0.05 if dn == 1 else 0.0)
            laps.append(
                LapRecord(
                    session_key=1,
                    year=2025,
                    circuit="TestCircuit",
                    driver_number=dn,
                    driver_code=f"D{dn}",
                    team_name="Team",
                    lap_number=ln,
                    start_ts=t_start,
                    finish_ts=t_start + dur,
                    lap_duration=dur,
                    stint_number=1,
                    compound="MEDIUM",
                    stint_lap=ln,
                    tyre_age=ln - 1,
                    is_pit_in=False,
                    is_pit_out=False,
                    is_neutralized=False,
                    is_clean=True,
                    gap_ahead_start=2.5 if dn == 1 else 30.0,
                    gap_ahead_finish=2.5 if dn == 1 else 30.0,
                    track_temp=35.0,
                    air_temp=25.0,
                    rainfall=0,
                    race_position_finish=1 if dn == 2 else 2,
                )
            )
    laps.sort(key=lambda x: (x.finish_ts, x.driver_number))
    return laps


def test_uncertainty_widens_with_horizon_and_accounts_for_correlation() -> None:
    priors = _dummy_priors()
    laps = _synthetic_race_laps()
    model = HierarchicalOnlineForecaster(priors, use_cross_car_pooling=True)
    model.reset("TestCircuit")
    for lp in laps:
        if lp.lap_number <= 8:
            model.observe(lp)

    f1 = model.predict(1, 1)
    f5 = model.predict(1, 5)
    f10 = model.predict(1, 10)
    assert f1 is not None
    assert f5 is not None
    assert f10 is not None
    assert f1.std < f5.std < f10.std

    # Cumulative 10-lap std must exceed naive independent sum sqrt(10) * sqrt(obs_var)
    c10 = model.predict_cumulative(1, 10)
    assert c10 is not None
    naive_indep_std = float(np.sqrt(10.0 * priors.obs_var))
    assert c10.std > naive_indep_std * 1.5


def test_cross_car_pooling_pulls_slope_toward_field_evidence() -> None:
    priors = _dummy_priors()
    model_pool = HierarchicalOnlineForecaster(priors, use_cross_car_pooling=True)
    model_nopool = HierarchicalOnlineForecaster(priors, use_cross_car_pooling=False)
    model_pool.reset("TestCircuit")
    model_nopool.reset("TestCircuit")

    # Car 2 runs 12 clean laps on HARD with unusually high degradation (0.18 s/lap vs 0.04 prior)
    for ln in range(2, 14):
        lp = LapRecord(
            session_key=1,
            year=2025,
            circuit="TestCircuit",
            driver_number=2,
            driver_code="D2",
            team_name="T",
            lap_number=ln,
            start_ts=1000.0 + ln * 90.0,
            finish_ts=1090.0 + ln * 90.0,
            lap_duration=90.0 - 0.06 * ln + 0.18 * (ln - 1),
            stint_number=1,
            compound="HARD",
            stint_lap=ln,
            tyre_age=ln - 1,
            is_pit_in=False,
            is_pit_out=False,
            is_neutralized=False,
            is_clean=True,
            gap_ahead_start=20.0,
            gap_ahead_finish=20.0,
            track_temp=35.0,
            air_temp=25.0,
            rainfall=0,
            race_position_finish=1,
        )
        model_pool.observe(lp)
        model_nopool.observe(lp)

    # Car 1 just completes its 2nd lap on HARD -> pooled model should already expect steeper deg!
    for ln in (15, 16):
        lp = LapRecord(
            session_key=1,
            year=2025,
            circuit="TestCircuit",
            driver_number=1,
            driver_code="D1",
            team_name="T",
            lap_number=ln,
            start_ts=1000.0 + ln * 90.0,
            finish_ts=1090.0 + ln * 90.0,
            lap_duration=90.0 - 0.06 * ln + 0.18 * (ln - 15),
            stint_number=2,
            compound="HARD",
            stint_lap=ln - 14,
            tyre_age=ln - 15,
            is_pit_in=False,
            is_pit_out=False,
            is_neutralized=False,
            is_clean=True,
            gap_ahead_start=20.0,
            gap_ahead_finish=20.0,
            track_temp=35.0,
            air_temp=25.0,
            rainfall=0,
            race_position_finish=2,
        )
        model_pool.observe(lp)
        model_nopool.observe(lp)

    p_pool = model_pool.posterior(1)
    p_nopool = model_nopool.posterior(1)
    assert p_pool is not None
    assert p_nopool is not None
    assert p_pool[0][1] > p_nopool[0][1] + 0.04


def test_red_flag_slow_lap_does_not_poison_causal_filter() -> None:
    """Regression test: a 170s restart lap must never poison subsequent 95s green-flag laps."""
    priors = _dummy_priors()
    model = FuelPersistenceForecaster(priors)
    model.reset("Suzuka")

    # Simulate an unflagged 172s red-flag restart lap on Lap 2 followed by normal 96s laps
    slow_lap = LapRecord(
        session_key=1,
        year=2024,
        circuit="Suzuka",
        driver_number=1,
        driver_code="VER",
        team_name="RBR",
        lap_number=2,
        start_ts=1000.0,
        finish_ts=1172.0,
        lap_duration=172.0,
        stint_number=1,
        compound="MEDIUM",
        stint_lap=2,
        tyre_age=1,
        is_pit_in=False,
        is_pit_out=False,
        is_neutralized=False,
        is_clean=False,
        gap_ahead_start=30.0,
        gap_ahead_finish=30.0,
        track_temp=35.0,
        air_temp=22.0,
        rainfall=0,
        race_position_finish=1,
    )
    model.observe(slow_lap)
    normal_lap = replace(
        slow_lap,
        lap_number=3,
        start_ts=1172.0,
        finish_ts=1268.0,
        lap_duration=96.0,
        stint_lap=3,
        tyre_age=2,
        is_clean=True,
    )
    model.observe(normal_lap)
    fc = model.predict(1, 1)
    assert fc is not None
    assert abs(fc.mean - (96.0 - 0.06)) < 1e-6


def _write_synthetic_raw_race(
    root: Path,
    *,
    mutate_future: bool,
) -> tuple[RaceSpec, float]:
    """Write raw OpenF1 JSON files into `root` with optional post-cutoff corruption."""
    spec = RaceSpec(
        session_key=9991,
        year=2025,
        circuit="TestCircuit",
        date="2025-05-01",
        split="holdout_2025",
    )
    rdir = root / "2025_9991_TestCircuit"
    rdir.mkdir(parents=True, exist_ok=True)
    t0 = 1_746_000_000.0

    def iso(ts: float) -> str:
        return datetime.fromtimestamp(ts, tz=UTC).isoformat()

    (rdir / "drivers.json").write_text(
        json.dumps(
            [
                {"driver_number": 1, "name_acronym": "VER", "team_name": "Red Bull"},
                {"driver_number": 4, "name_acronym": "NOR", "team_name": "McLaren"},
            ]
        ),
        encoding="utf-8",
    )

    laps_payload: list[dict[str, object]] = []
    cutoff_ts = t0 + 10 * 90.0 + 91.0
    for ln in range(1, 19):
        for dn, offset in ((1, 0.0), (4, 1.4)):
            st = t0 + (ln - 1) * 90.0 + offset
            dur = 90.0 + 0.05 * ln + (22.0 if (ln == 12 and dn == 1) else 0.0)
            if mutate_future and st + dur > cutoff_ts + 0.5:
                dur += 35.0
            laps_payload.append(
                {
                    "driver_number": dn,
                    "lap_number": ln,
                    "date_start": iso(st),
                    "lap_duration": dur,
                    "is_pit_out_lap": (ln == 13 and dn == 1),
                }
            )
    (rdir / "laps.json").write_text(json.dumps(laps_payload), encoding="utf-8")

    stints_payload: list[dict[str, object]] = [
        {
            "driver_number": 1,
            "stint_number": 1,
            "lap_start": 1,
            "compound": "MEDIUM",
            "tyre_age_at_start": 0,
        },
        {
            "driver_number": 4,
            "stint_number": 1,
            "lap_start": 1,
            "compound": "MEDIUM",
            "tyre_age_at_start": 0,
        },
        {
            "driver_number": 1,
            "stint_number": 2,
            "lap_start": 12,
            "compound": "SOFT" if mutate_future else "HARD",
            "tyre_age_at_start": 0,
        },
    ]
    (rdir / "stints.json").write_text(json.dumps(stints_payload), encoding="utf-8")

    # Future pit stop at L12 (> cutoff_ts at L10), plus Case-1 stint start at pit_lap=12
    pit_ts = t0 + 12 * 90.0 + 21.0
    (rdir / "pit.json").write_text(
        json.dumps(
            [
                {
                    "driver_number": 1,
                    "lap_number": 12,
                    "date": iso(pit_ts),
                    "lane_duration": 22.0,
                    "pit_duration": 2.4,
                }
            ]
        ),
        encoding="utf-8",
    )

    rc_payload: list[dict[str, object]] = [
        {"date": iso(t0 - 10.0), "flag": "GREEN", "message": "GREEN LIGHT - PIT EXIT OPEN"},
    ]
    if mutate_future:
        rc_payload.append(
            {"date": iso(cutoff_ts + 50.0), "flag": "", "message": "SAFETY CAR DEPLOYED"}
        )
        rc_payload.append(
            {"date": iso(t0 + 18 * 90.0), "flag": "CHEQUERED", "message": "CHEQUERED FLAG"}
        )
    (rdir / "race_control.json").write_text(json.dumps(rc_payload), encoding="utf-8")

    weather_payload = [
        {
            "date": iso(t0 - 5.0),
            "track_temperature": 32.0,
            "air_temperature": 22.0,
            "rainfall": 0,
        },
    ]
    if mutate_future:
        weather_payload.append(
            {
                "date": iso(cutoff_ts + 10.0),
                "track_temperature": 58.0,
                "air_temperature": 30.0,
                "rainfall": 1,
            }
        )
    (rdir / "weather.json").write_text(json.dumps(weather_payload), encoding="utf-8")
    return spec, cutoff_ts


def test_load_race_and_engine_strictly_causal_on_raw_json(tmp_path: Path) -> None:
    """Mutating future OpenF1 JSON after cutoff must keep records and forecasts identical."""
    orig_dir = tmp_path / "orig"
    mut_dir = tmp_path / "mut"
    spec_o, cutoff_ts = _write_synthetic_raw_race(orig_dir, mutate_future=False)
    spec_m, _ = _write_synthetic_raw_race(mut_dir, mutate_future=True)

    race_o = load_race(spec_o, orig_dir)
    race_m = load_race(spec_m, mut_dir)

    laps_o = [lp for lp in race_o.laps if lp.finish_ts <= cutoff_ts]
    laps_m = [lp for lp in race_m.laps if lp.finish_ts <= cutoff_ts]
    assert laps_o == laps_m

    priors = _dummy_priors()
    eng_o = StrategyEngine(priors)
    eng_m = StrategyEngine(priors)
    eng_o.reset(spec_o.session_key, spec_o.year, spec_o.circuit, 18)
    eng_m.reset(spec_m.session_key, spec_m.year, spec_m.circuit, 18)

    for ev in build_event_stream(race_o, orig_dir):
        if ev.event_ts <= cutoff_ts:
            eng_o.observe(ev)
    for ev in build_event_stream(race_m, mut_dir):
        if ev.event_ts <= cutoff_ts:
            eng_m.observe(ev)

    assert eng_o.snapshot().model_dump() == eng_m.snapshot().model_dump()

    # Also verify all four pace models, CausalFeatureStream, and OnlineACI directly via load_race().
    for factory in (
        lambda: FuelPersistenceForecaster(priors),
        lambda: OnlineLocalLinearForecaster(priors),
        lambda: HierarchicalOnlineForecaster(priors, pooling_mode="none"),
        lambda: HierarchicalOnlineForecaster(priors, pooling_mode="team_adaptive"),
    ):
        mo, mm = factory(), factory()
        mo.reset(spec_o.circuit)
        mm.reset(spec_m.circuit)
        for lp in laps_o:
            mo.observe(lp)
        for lp in laps_m:
            mm.observe(lp)
        for h in (1, 3, 5, 10):
            fo, fm = mo.predict(1, h), mm.predict(1, h)
            assert fo == fm

    so, sm = CausalFeatureStream(priors), CausalFeatureStream(priors)
    so.reset(spec_o.circuit, 18)
    sm.reset(spec_m.circuit, 18)
    ao, am = OnlineACI(alpha=0.20), OnlineACI(alpha=0.20)
    for lp in laps_o:
        ao.resolve_if_present(lp)
        so.observe(lp)
    for lp in laps_m:
        am.resolve_if_present(lp)
        sm.observe(lp)
    bo = so.build_features(laps_o[-1], 5)
    bm = sm.build_features(laps_m[-1], 5)
    assert bo is not None
    assert bm is not None
    np.testing.assert_array_equal(bo[0], bm[0])
    assert ao.q == am.q


def test_chequered_and_infringement_flags_and_pit_exit_semantics(tmp_path: Path) -> None:
    """CHEQUERED/infringement never trigger RED and Case-1 pit-in keeps old stint."""
    assert classify_track_status_event("CHEQUERED FLAG", flag="CHEQUERED", current="GREEN") is None
    assert (
        classify_track_status_event(
            "INCIDENT INVOLVING CAR 6 (HAD) NOTED - RED FLAG INFRINGEMENT",
            flag="",
            current="GREEN",
        )
        is None
    )
    assert (
        classify_track_status_event("RED FLAG - RACE SUSPENDED", flag="", current="GREEN") == "RED"
    )
    assert classify_track_status_event("RACE WILL RESUME AT 15:33", flag="", current="RED") is None
    assert classify_track_status_event("TRACK CLEAR", flag="CLEAR", current="RED") is None
    assert classify_track_status_event("SESSION STARTED", flag="", current="RED") == "GREEN"

    spec, _ = _write_synthetic_raw_race(tmp_path, mutate_future=True)
    race = load_race(spec, tmp_path)
    # Only the genuine SC (plus CHEQUERED FLAG does NOT open a RED interval)
    assert all(iv.kind != "RED" for iv in race.neutralized)
    # Pit-in lap (L12) on Case-1 stint stays on stint 1 MEDIUM and is NOT pit-out
    l12 = next(lp for lp in race.laps if lp.driver_number == 1 and lp.lap_number == 12)
    l13 = next(lp for lp in race.laps if lp.driver_number == 1 and lp.lap_number == 13)
    assert l12.is_pit_in
    assert not l12.is_pit_out
    assert l12.stint_number == 1
    assert l12.compound == "MEDIUM"
    assert l13.is_pit_out
    assert not l13.is_pit_in
    assert l13.stint_number == 2
    assert l13.compound == "SOFT"
    assert all(not (lp.is_pit_in and lp.is_pit_out) for lp in race.laps)

    stream = build_event_stream(race, tmp_path)
    pit_ev = next(ev for ev in stream if isinstance(ev, PitEvent))
    assert pit_ev.event_ts == pit_ev.pit.pit_ts


def test_stop_and_go_penalty_and_drive_through_tyre_stop_protection() -> None:
    tracker = CausalPenaltyTracker()
    tracker.observe(
        RaceControlEvent(
            event_ts=100.0,
            lap_number=3,
            category="Other",
            flag="",
            message="FIA STEWARDS: 10 SECOND STOP-AND-GO PENALTY FOR CAR 43 (COL)",
        )
    )
    assert tracker.unserved_seconds(43) == 10.0

    tracker.observe(
        RaceControlEvent(
            event_ts=120.0,
            lap_number=4,
            category="Other",
            flag="",
            message="FIA STEWARDS: DRIVE THROUGH PENALTY FOR CAR 10 (GAS)",
        )
    )
    assert tracker.has_unserved_drive_through(10)

    # A normal tyre-change pit stop must NOT clear a DRIVE_THROUGH penalty
    from f1_core.core.types import PitStopRecord

    tracker.observe(
        PitEvent(
            event_ts=200.0,
            pit=PitStopRecord(
                session_key=1,
                year=2025,
                circuit="TestCircuit",
                driver_number=10,
                driver_code="GAS",
                lap_number=8,
                pit_ts=200.0,
                lane_duration=22.0,
                stop_duration=2.5,
                is_neutralized=False,
                compound_before="MEDIUM",
                compound_after="HARD",
                tyre_age_before=8,
            ),
        )
    )
    assert tracker.has_unserved_drive_through(10)


def test_metrics_edge_cases_and_race_clustered_bootstrap() -> None:
    crps_zero = gaussian_crps(np.array([10.0]), np.array([7.5]), np.array([0.0]))
    assert abs(float(crps_zero[0]) - 2.5) < 1e-4

    ece = ece_score(np.array([0.0, 1.0, 0.0, 1.0]), np.array([0.1, 0.9, 0.1, 0.9]), n_bins=10)
    assert abs(ece - 0.1) < 1e-9

    with pytest.raises(ValueError, match="Unsupported bootstrap metric"):
        cluster_bootstrap_diff([], [], metric="invalid")

    pts_a = [
        ScoredPoint(
            "2025_A",
            "A",
            2025,
            "holdout_2025",
            "D1",
            "MEDIUM",
            i,
            f"A_{i}",
            5,
            90.0,
            90.2,
            0.5,
            False,
            True,
        )
        for i in range(1, 5)
    ] + [
        ScoredPoint(
            "2025_B",
            "B",
            2025,
            "holdout_2025",
            "D1",
            "MEDIUM",
            i,
            f"B_{i}",
            5,
            90.0,
            90.4,
            0.5,
            False,
            True,
        )
        for i in range(1, 5)
    ]
    pts_b = [replace(p, pred_mean=90.8) for p in pts_a]
    boot_race = cluster_bootstrap_diff(pts_a, pts_b, metric="mae")
    assert boot_race["n_clusters"] == 2.0
    assert boot_race["n_paired"] == 8.0

    # Straddling lap boundary in compute_pit_corrected_positions:
    # Driver 2 (stops=1) finished L19 at 912s (~1002s at L20) vs Driver 1 (stops=0) at 1000s (+22s).
    ranks = compute_pit_corrected_positions(
        [(1, 20, 1000.0, 0, 0.0), (2, 19, 912.0, 1, 0.0)],
        pit_loss_s=22.0,
        ref_lap_s=90.0,
    )
    assert ranks == {2: 1, 1: 2}
