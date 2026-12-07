"""Causal SC/VSC hazard feature extraction, active-SC exclusion, and model tests."""

from __future__ import annotations

import json
import math
from collections.abc import Mapping, Sequence
from dataclasses import replace
from datetime import UTC, datetime
from pathlib import Path
from typing import cast

import numpy as np
import pytest
from pydantic import ValidationError

from f1_core.core.types import LapRecord, NeutralizedInterval, RaceData, RaceSpec, SplitName
from f1_core.models.sc_hazard import (
    SC_FEATURE_NAMES,
    SCHazardFeatures,
    SCHazardModelBundle,
    SCHazardObservation,
    SCHazardPrediction,
    evaluate_sc_hazard_benchmark,
    extract_sc_hazard_observations,
    fit_circuit_sc_rates,
    fit_loro_circuit_sc_rates,
)

BASE_EPOCH = 1_746_100_000.0


def _iso(ts: float) -> str:
    return datetime.fromtimestamp(ts, tz=UTC).isoformat()


def _make_lap(
    *,
    session_key: int,
    circuit: str,
    driver_number: int,
    lap_number: int,
    start_ts: float,
    lap_duration: float,
    gap_ahead_finish: float,
    compound: str = "MEDIUM",
    track_temp: float = 34.0,
    rainfall: int = 0,
    race_position_finish: int = 1,
) -> LapRecord:
    return LapRecord(
        session_key=session_key,
        year=2025,
        circuit=circuit,
        driver_number=driver_number,
        driver_code=f"D{driver_number:02d}",
        team_name=f"Team{(driver_number - 1) // 2 + 1}",
        lap_number=lap_number,
        start_ts=start_ts,
        finish_ts=start_ts + lap_duration,
        lap_duration=lap_duration,
        stint_number=1,
        compound=compound,
        stint_lap=lap_number,
        tyre_age=lap_number - 1,
        is_pit_in=False,
        is_pit_out=False,
        is_neutralized=False,
        is_clean=lap_number >= 2,
        gap_ahead_start=gap_ahead_finish,
        gap_ahead_finish=gap_ahead_finish,
        track_temp=track_temp,
        air_temp=24.0,
        rainfall=rainfall,
        race_position_finish=race_position_finish,
    )


def _build_field_race(
    *,
    session_key: int = 9940,
    year: int = 2025,
    circuit: str = "TestCircuit",
    split: SplitName = "holdout_2025",
    total_laps: int = 24,
    lap_duration: float = 90.0,
    neutralized: list[NeutralizedInterval] | None = None,
    car_gaps: tuple[float, ...] = (30.0, 0.7, 1.2, 2.8, 0.9),
) -> tuple[RaceData, dict[int, float]]:
    """Build a deterministic 5-car race and return (RaceData, leader_finish_ts_by_lap)."""
    spec = RaceSpec(
        session_key=session_key,
        year=year,
        circuit=circuit,
        date=f"{year}-05-01",
        split=split,
    )
    laps: list[LapRecord] = []
    leader_finish: dict[int, float] = {}

    cumulative_offsets: list[float] = [0.0]
    for g in car_gaps[1:]:
        cumulative_offsets.append(cumulative_offsets[-1] + g)

    for ln in range(1, total_laps + 1):
        lap_start_leader = BASE_EPOCH + (ln - 1) * lap_duration
        leader_finish[ln] = lap_start_leader + lap_duration
        for idx, (offset, gap_ahead) in enumerate(
            zip(cumulative_offsets, car_gaps, strict=True), start=1
        ):
            laps.append(
                _make_lap(
                    session_key=session_key,
                    circuit=circuit,
                    driver_number=idx,
                    lap_number=ln,
                    start_ts=lap_start_leader + offset,
                    lap_duration=lap_duration,
                    gap_ahead_finish=gap_ahead,
                    race_position_finish=idx,
                )
            )

    laps.sort(key=lambda lp: (lp.finish_ts, lp.driver_number))
    race = RaceData(
        spec=spec,
        total_laps=total_laps,
        laps=laps,
        neutralized=list(neutralized) if neutralized is not None else [],
    )
    return race, leader_finish


def _write_sidecar_events(
    data_dir: Path,
    race: RaceData,
    *,
    race_control: Sequence[Mapping[str, object]],
    weather: Sequence[Mapping[str, object]],
) -> None:
    rdir = (
        data_dir / f"{race.spec.year}_{race.spec.session_key}_{race.spec.circuit.replace(' ', '_')}"
    )
    rdir.mkdir(parents=True, exist_ok=True)
    (rdir / "race_control.json").write_text(json.dumps(race_control), encoding="utf-8")
    (rdir / "weather.json").write_text(json.dumps(weather), encoding="utf-8")


def test_sc_features_strictly_causal_under_future_mutation(tmp_path: Path) -> None:
    """Mutating yellow flags, rainfall, or lap gaps after lap t leaves lap t features identical."""
    race_orig, leader_ts = _build_field_race(session_key=9941, total_laps=18)
    cutoff_lap = 8
    cutoff_ts = leader_ts[cutoff_lap]

    base_rc: list[dict[str, object]] = [
        # Older than 300s before cutoff -> must expire before lap 8.
        {
            "date": _iso(cutoff_ts - 350.0),
            "lap_number": 4,
            "category": "Flag",
            "flag": "YELLOW",
            "message": "YELLOW IN TRACK SECTOR 1",
        },
        # Inside (cutoff - 300, cutoff] -> must be counted (2 yellows).
        {
            "date": _iso(cutoff_ts - 180.0),
            "lap_number": 6,
            "category": "Flag",
            "flag": "YELLOW",
            "message": "YELLOW IN TRACK SECTOR 3",
        },
        {
            "date": _iso(cutoff_ts - 40.0),
            "lap_number": 8,
            "category": "Flag",
            "flag": "DOUBLE YELLOW",
            "message": "DOUBLE YELLOW IN TRACK SECTOR 7",
        },
        # Steward note mentioning YELLOW must NOT count as a yellow flag.
        {
            "date": _iso(cutoff_ts - 20.0),
            "lap_number": 8,
            "category": "Other",
            "flag": None,
            "message": "INCIDENT INVOLVING CAR 2 NOTED - YELLOW FLAG INFRINGEMENT",
        },
        # Track limits: one expired (>450s ago), one active inside (cutoff - 450, cutoff].
        {
            "date": _iso(cutoff_ts - 500.0),
            "lap_number": 2,
            "category": "Other",
            "flag": None,
            "message": "CAR 3 TIME DELETED - TRACK LIMITS AT TURN 4",
        },
        {
            "date": _iso(cutoff_ts - 200.0),
            "lap_number": 6,
            "category": "Other",
            "flag": None,
            "message": "CAR 4 TIME DELETED - TRACK LIMITS AT TURN 10",
        },
    ]

    base_weather: list[dict[str, object]] = [
        {
            "date": _iso(cutoff_ts - 620.0),
            "track_temperature": 36.0,
            "air_temperature": 24.0,
            "rainfall": 0,
            "wind_speed": 2.0,
        },
        {
            "date": _iso(cutoff_ts - 30.0),
            "track_temperature": 33.5,
            "air_temperature": 23.0,
            "rainfall": 0,
            "wind_speed": 2.5,
        },
    ]

    orig_dir = tmp_path / "orig"
    _write_sidecar_events(orig_dir, race_orig, race_control=base_rc, weather=base_weather)

    # Mutate everything strictly AFTER cutoff_ts: race_control yellows & track limits,
    # rainfall + track_temp spike, non-leader lap-t and all >t lap gaps + WET compound,
    # and inject a new SC starting at lap t + 2.
    sc_start = leader_ts[cutoff_lap + 2] - 15.0
    sc_end = leader_ts[cutoff_lap + 4] + 10.0
    mut_rc = [
        *base_rc,
        {
            "date": _iso(cutoff_ts + 0.5),
            "lap_number": 8,
            "category": "Flag",
            "flag": "DOUBLE YELLOW",
            "message": "DOUBLE YELLOW IN TRACK SECTOR 2",
        },
        {
            "date": _iso(cutoff_ts + 10.0),
            "lap_number": 9,
            "category": "Other",
            "flag": None,
            "message": "CAR 2 TIME DELETED - TRACK LIMITS AT TURN 1",
        },
        {
            "date": _iso(sc_start),
            "lap_number": 10,
            "category": "SafetyCar",
            "flag": None,
            "message": "SAFETY CAR DEPLOYED",
        },
    ]
    mut_weather = [
        *base_weather,
        {
            "date": _iso(cutoff_ts + 0.5),
            "track_temperature": 55.0,
            "air_temperature": 29.0,
            "rainfall": 1,
            "wind_speed": 9.0,
        },
    ]

    mut_laps: list[LapRecord] = []
    for lp in race_orig.laps:
        if lp.finish_ts > cutoff_ts:
            mut_laps.append(
                replace(
                    lp,
                    gap_ahead_finish=0.15,
                    compound="WET",
                    track_temp=55.0,
                    rainfall=1,
                )
            )
        else:
            mut_laps.append(lp)

    race_mut = RaceData(
        spec=race_orig.spec,
        total_laps=race_orig.total_laps,
        laps=mut_laps,
        neutralized=[NeutralizedInterval(kind="SC", start_ts=sc_start, end_ts=sc_end)],
    )
    mut_dir = tmp_path / "mut"
    _write_sidecar_events(mut_dir, race_mut, race_control=mut_rc, weather=mut_weather)

    circ_rates = {"TestCircuit": 0.04}
    obs_orig = extract_sc_hazard_observations([race_orig], orig_dir, circ_rates, 0.03, horizon=5)
    obs_mut = extract_sc_hazard_observations([race_mut], mut_dir, circ_rates, 0.03, horizon=5)

    orig_at_t = [o for o in obs_orig if o.lap_number == cutoff_lap]
    mut_at_t = [o for o in obs_mut if o.lap_number == cutoff_lap]
    assert len(orig_at_t) == 1
    assert len(mut_at_t) == 1

    # Features at lap t must be bit-identical under all future mutations.
    assert orig_at_t[0].features == mut_at_t[0].features
    np.testing.assert_array_equal(orig_at_t[0].features.to_array(), mut_at_t[0].features.to_array())

    # Confirm concrete causal feature values at lap 8.
    feats = orig_at_t[0].features
    assert feats.lap_number == pytest.approx(8.0)
    assert feats.is_opening_phase == 0.0
    assert feats.is_late_phase == 0.0
    assert feats.pack_compression_1_5s == pytest.approx(3.0)
    assert feats.pack_compression_1_0s == pytest.approx(2.0)
    assert feats.yellow_flags_recent == pytest.approx(2.0)
    assert feats.track_limits_recent == pytest.approx(1.0)
    assert feats.rainfall == 0.0
    assert feats.track_temp == pytest.approx(33.5)
    assert feats.track_temp_delta_10m == pytest.approx(-2.5)
    assert feats.is_wet_tyres_active == 0.0
    assert feats.circuit_sc_rate == pytest.approx(0.04)
    assert feats.laps_since_neutralized == pytest.approx(8.0)

    # Confirm the future SC at lap t + 2 flipped the ground-truth label from 0 to 1.
    assert orig_at_t[0].y_sc_vsc_starts_in_h == 0
    assert mut_at_t[0].y_sc_vsc_starts_in_h == 1


def test_active_sc_exclusion_and_horizon_labeling() -> None:
    """Laps under active SC/RED are excluded; SC/VSC in (t, t+5] -> y=1, at t+8 -> y=0."""
    race_base, leader_ts = _build_field_race(session_key=9942, total_laps=25)

    sc_early = NeutralizedInterval(
        kind="SC",
        start_ts=leader_ts[5] + 20.0,
        end_ts=leader_ts[8] + 30.0,
    )
    red_mid = NeutralizedInterval(
        kind="RED",
        start_ts=leader_ts[10] + 15.0,
        end_ts=leader_ts[11] + 20.0,
    )
    vsc_late = NeutralizedInterval(
        kind="VSC",
        start_ts=leader_ts[19] + 20.0,
        end_ts=leader_ts[21] + 20.0,
    )
    race = RaceData(
        spec=race_base.spec,
        total_laps=race_base.total_laps,
        laps=race_base.laps,
        neutralized=[sc_early, red_mid, vsc_late],
    )

    obs = extract_sc_hazard_observations(
        [race],
        data_dir=None,
        circuit_rates={"TestCircuit": 0.05},
        global_rate=0.03,
        horizon=5,
    )
    by_lap = {o.lap_number: o for o in obs}

    # Laps 6, 7, 8 (active SC), lap 11 (active RED), and lap 20 (active VSC) must be excluded.
    for excluded in (6, 7, 8, 11, 20):
        assert excluded not in by_lap

    # Only laps 1..total_laps - horizon (= 20) can be scored.
    assert max(by_lap) <= 20

    # Laps 1..5 all see sc_early starting in (t, t+5] -> y=1.
    for ln in range(1, 6):
        assert by_lap[ln].y_sc_vsc_starts_in_h == 1
        assert by_lap[ln].features.laps_since_neutralized == pytest.approx(float(ln))
    assert by_lap[3].features.is_opening_phase == 1.0
    assert by_lap[4].features.is_opening_phase == 0.0

    # Lap 9 is first green lap after sc_early ended between laps 8 and 9.
    assert by_lap[9].features.laps_since_neutralized == pytest.approx(1.0)
    assert by_lap[10].features.laps_since_neutralized == pytest.approx(2.0)
    # RED flag starting during lap 11 must NOT trigger SC/VSC positive target.
    assert by_lap[9].y_sc_vsc_starts_in_h == 0
    assert by_lap[10].y_sc_vsc_starts_in_h == 0

    # Lap 12 is first green lap after RED ended between laps 11 and 12.
    # vsc_late starts during lap 20 (t + 8 from lap 12) -> must be y=0!
    assert by_lap[12].features.laps_since_neutralized == pytest.approx(1.0)
    assert by_lap[12].y_sc_vsc_starts_in_h == 0
    assert by_lap[14].y_sc_vsc_starts_in_h == 0

    # Laps 15..19 have vsc_late starting in (t, t+5] -> y=1!
    for ln in range(15, 20):
        assert by_lap[ln].y_sc_vsc_starts_in_h == 1
    assert by_lap[19].features.is_late_phase == 1.0


def test_sc_hazard_bundle_predict_validation_and_benchmark() -> None:
    """SCHazardModelBundle.predict returns valid predictions and rejects malformed features."""
    rng = np.random.default_rng(11)
    horizon = 5
    train_obs: list[SCHazardObservation] = []

    for idx in range(280):
        lap_num = float(1 + (idx % 50))
        lap_frac = lap_num / 55.0
        is_open = 1.0 if lap_num <= 3.0 else 0.0
        is_late = 1.0 if lap_frac >= 0.75 else 0.0
        pack_1_0 = float(rng.integers(0, 9))
        pack_1_5 = pack_1_0 + float(rng.integers(0, 5))
        yellows = float(rng.integers(0, 5))
        limits = float(rng.integers(0, 6))
        rain = float(rng.choice([0.0, 1.0], p=[0.8, 0.2]))
        temp = float(rng.uniform(22.0, 48.0))
        temp_delta = float(rng.normal(0.0, 1.5))
        wet_tyres = 1.0 if rain > 0.0 and rng.random() < 0.8 else 0.0
        circ_rate = float(rng.choice([0.015, 0.035, 0.065]))
        laps_since = float(rng.integers(1, 25))

        logit = (
            -2.4 + 0.75 * yellows + 1.3 * rain + 0.9 * is_open + 0.20 * pack_1_0 + 18.0 * circ_rate
        )
        prob = 1.0 / (1.0 + math.exp(-logit))
        y = int(rng.random() < prob)

        feats = SCHazardFeatures(
            lap_number=lap_num,
            lap_fraction=lap_frac,
            is_opening_phase=is_open,
            is_late_phase=is_late,
            pack_compression_1_5s=pack_1_5,
            pack_compression_1_0s=pack_1_0,
            yellow_flags_recent=yellows,
            track_limits_recent=limits,
            rainfall=rain,
            track_temp=temp,
            track_temp_delta_10m=temp_delta,
            is_wet_tyres_active=wet_tyres,
            circuit_sc_rate=circ_rate,
            laps_since_neutralized=laps_since,
        )
        assert feats.to_array().shape == (len(SC_FEATURE_NAMES),)
        train_obs.append(
            SCHazardObservation(
                race_label=f"2024_Circuit{idx % 6}",
                circuit=f"Circuit{idx % 6}",
                split="train_2024",
                lap_number=int(lap_num),
                cutoff_ts=BASE_EPOCH + lap_num * 90.0,
                features=feats,
                y_sc_vsc_starts_in_h=y,
            )
        )

    bundle = SCHazardModelBundle.fit(
        train_obs,
        horizon=horizon,
        circuit_sc_rates={"Circuit0": 0.035},
        global_sc_rate=0.035,
    )

    high_risk = SCHazardFeatures(
        lap_number=2.0,
        lap_fraction=2.0 / 55.0,
        is_opening_phase=1.0,
        is_late_phase=0.0,
        pack_compression_1_5s=11.0,
        pack_compression_1_0s=8.0,
        yellow_flags_recent=4.0,
        track_limits_recent=3.0,
        rainfall=1.0,
        track_temp=24.0,
        track_temp_delta_10m=-3.0,
        is_wet_tyres_active=1.0,
        circuit_sc_rate=0.065,
        laps_since_neutralized=2.0,
    )
    low_risk = SCHazardFeatures(
        lap_number=28.0,
        lap_fraction=28.0 / 55.0,
        is_opening_phase=0.0,
        is_late_phase=0.0,
        pack_compression_1_5s=1.0,
        pack_compression_1_0s=0.0,
        yellow_flags_recent=0.0,
        track_limits_recent=0.0,
        rainfall=0.0,
        track_temp=40.0,
        track_temp_delta_10m=0.2,
        is_wet_tyres_active=0.0,
        circuit_sc_rate=0.015,
        laps_since_neutralized=20.0,
    )

    pred_high = bundle.predict(high_risk)
    pred_low = bundle.predict(low_risk)
    pred_const = bundle.predict(high_risk, model="constant")
    pred_gbdt_high = bundle.predict(high_risk, model="gbdt")
    pred_gbdt_low = bundle.predict(low_risk, model="gbdt")
    assert isinstance(pred_high, SCHazardPrediction)
    assert isinstance(pred_low, SCHazardPrediction)
    assert 0.0 <= pred_high.prob_sc_vsc_next_h <= 1.0
    assert 0.0 <= pred_low.prob_sc_vsc_next_h <= 1.0
    assert pred_high.prob_sc_vsc_next_h > pred_low.prob_sc_vsc_next_h
    assert pred_const.prob_sc_vsc_next_h == pytest.approx(bundle.train_pos_rate)
    assert pred_gbdt_high.prob_sc_vsc_next_h > pred_gbdt_low.prob_sc_vsc_next_h
    assert pred_high.per_lap_hazard == pytest.approx(
        1.0 - (1.0 - pred_high.prob_sc_vsc_next_h) ** (1.0 / horizon)
    )
    assert pred_low.per_lap_hazard == pytest.approx(
        1.0 - (1.0 - pred_low.prob_sc_vsc_next_h) ** (1.0 / horizon)
    )

    # Pydantic validation rejects malformed SCHazardFeatures and SCHazardPrediction.
    payload = high_risk.model_dump()
    for bad_update in (
        {"lap_number": 0.0},
        {"lap_fraction": 1.2},
        {"lap_fraction": -0.1},
        {"is_opening_phase": 1.5},
        {"is_late_phase": -0.1},
        {"pack_compression_1_5s": -1.0},
        {"pack_compression_1_0s": -0.5},
        {"yellow_flags_recent": -1.0},
        {"track_limits_recent": -2.0},
        {"rainfall": 2.0},
        {"track_temp": math.nan},
        {"track_temp_delta_10m": math.inf},
        {"is_wet_tyres_active": 1.5},
        {"circuit_sc_rate": -0.05},
        {"circuit_sc_rate": 1.1},
        {"laps_since_neutralized": -1.0},
        {"unexpected_field": 1.0},
    ):
        with pytest.raises(ValidationError):
            SCHazardFeatures.model_validate({**payload, **bad_update})

    with pytest.raises(ValidationError):
        SCHazardPrediction(prob_sc_vsc_next_h=1.2, per_lap_hazard=0.1)
    with pytest.raises(ValidationError):
        SCHazardPrediction(prob_sc_vsc_next_h=0.2, per_lap_hazard=-0.01)
    with pytest.raises(ValidationError):
        SCHazardPrediction(prob_sc_vsc_next_h=math.nan, per_lap_hazard=0.1)
    with pytest.raises(ValidationError):
        SCHazardPrediction.model_validate(
            {"prob_sc_vsc_next_h": 0.2, "per_lap_hazard": 0.04, "extra": 1}
        )

    # Verify Empirical-Bayes circuit rate fitting and full benchmark runner on synthetic races.
    r_tr_1, lts1 = _build_field_race(
        session_key=9950,
        year=2024,
        circuit="CircA",
        split="train_2024",
        total_laps=30,
    )
    r_tr_1.neutralized = [
        NeutralizedInterval("SC", lts1[6] + 10.0, lts1[8] + 10.0),
        NeutralizedInterval("VSC", lts1[18] + 10.0, lts1[19] + 10.0),
    ]
    r_tr_2, _ = _build_field_race(
        session_key=9951,
        year=2024,
        circuit="CircB",
        split="train_2024",
        total_laps=30,
    )
    circ_rates, global_rate = fit_circuit_sc_rates([r_tr_1, r_tr_2], shrink_k=150.0)
    assert global_rate == pytest.approx(2.0 / 60.0)
    assert circ_rates["CircA"] == pytest.approx((2.0 + 150.0 * global_rate) / 180.0)
    assert circ_rates["CircB"] == pytest.approx((0.0 + 150.0 * global_rate) / 180.0)
    assert circ_rates["CircA"] > circ_rates["CircB"]

    r_ev_1, ltse1 = _build_field_race(
        session_key=9960,
        year=2025,
        circuit="CircA",
        split="holdout_2025",
        total_laps=30,
    )
    r_ev_1.neutralized = [NeutralizedInterval("SC", ltse1[10] + 10.0, ltse1[12] + 10.0)]
    r_ev_2, _ = _build_field_race(
        session_key=9961,
        year=2025,
        circuit="CircB",
        split="holdout_2025",
        total_laps=30,
    )

    fitted, report = evaluate_sc_hazard_benchmark(
        train_races=[r_tr_1, r_tr_2],
        eval_splits={"holdout_2025": [r_ev_1, r_ev_2]},
        data_dir=None,
        horizon=5,
    )
    assert isinstance(fitted, SCHazardModelBundle)
    splits = cast(dict[str, dict[str, object]], report["splits"])
    holdout = splits["holdout_2025"]
    models = cast(dict[str, dict[str, float]], holdout["models"])
    assert set(models) == {"SCB0_ConstantRate", "SCB1_SimpleLogistic", "SCM1_DynamicHazardGBDT"}
    for metrics in models.values():
        assert set(metrics) == {"n", "pos_rate", "brier", "logloss", "ece", "pr_auc", "roc_auc"}
    boot_scb1 = cast(dict[str, float], holdout["boot_scb1_minus_scb0"])
    boot_b0 = cast(dict[str, float], holdout["boot_scm1_minus_scb0"])
    boot_b1 = cast(dict[str, float], holdout["boot_scm1_minus_scb1"])
    assert boot_scb1["n_clusters"] == 2.0
    assert boot_b0["n_clusters"] == 2.0
    assert boot_b1["n_clusters"] == 2.0
    perm = cast(list[dict[str, object]], holdout["permutation_importance"])
    assert len(perm) == len(SC_FEATURE_NAMES)


def test_dynamic_wet_tyres_active_resets_and_loro_excludes_own_race() -> None:
    """is_wet_tyres_active drops back to 0.0 when cars switch back to dry tyres."""
    race_base, _ = _build_field_race(session_key=9970, total_laps=20)
    patched_laps: list[LapRecord] = []
    for lp in race_base.laps:
        if 4 <= lp.lap_number <= 7:
            patched_laps.append(replace(lp, compound="INTERMEDIATE"))
        else:
            patched_laps.append(replace(lp, compound="MEDIUM"))
    race = RaceData(
        spec=race_base.spec,
        total_laps=race_base.total_laps,
        laps=patched_laps,
        neutralized=[],
    )
    obs = extract_sc_hazard_observations([race], None, {"TestCircuit": 0.03}, 0.03, horizon=5)
    by_lap = {o.lap_number: o for o in obs}
    assert by_lap[5].features.is_wet_tyres_active == 1.0
    # After _ACTIVE_CAR_LAP_LAG (=2) dry laps (laps 8, 9, 10), all active latest laps are MEDIUM.
    assert by_lap[11].features.is_wet_tyres_active == 0.0

    r_sc, lts_sc = _build_field_race(
        session_key=9971, year=2024, circuit="TrackX", split="train_2024", total_laps=20
    )
    r_sc.neutralized = [NeutralizedInterval("SC", lts_sc[5] + 5.0, lts_sc[7] + 5.0)]
    r_clean, _ = _build_field_race(
        session_key=9972, year=2024, circuit="TrackY", split="train_2024", total_laps=20
    )
    loro, full_rates, _ = fit_loro_circuit_sc_rates([r_sc, r_clean], shrink_k=10.0)
    assert full_rates["TrackX"] > full_rates["TrackY"]
    assert loro["2024_TrackX"] == pytest.approx(0.0)
    assert loro["2024_TrackY"] > 0.0
