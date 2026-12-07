"""Runtime edge validation tests for Pydantic OpenF1 schemas and RaceSnapshot exports."""

from __future__ import annotations

import math
from pathlib import Path

import pytest
from pydantic import ValidationError

from f1_core.core.snapshot import CarSnapshot, RaceSnapshot
from f1_core.ingest.loader import resolve_pit_compounds
from f1_core.ingest.schemas import (
    RawLapPayload,
    RawStintPayload,
    load_drivers_json,
    load_laps_json,
    load_pits_json,
    load_race_control_json,
    load_stints_json,
    load_weather_json,
)

DATA_DIR = Path(__file__).resolve().parents[1] / "data"


@pytest.mark.skipif(
    not (DATA_DIR / "2025_10014_Sakhir" / "laps.json").exists(),
    reason="Local OpenF1 snapshot cache not present in CI",
)
def test_real_bahrain_2025_json_files_pass_pydantic_edge_validation() -> None:
    rdir = DATA_DIR / "2025_10014_Sakhir"
    assert len(load_laps_json(rdir / "laps.json")) > 1000
    assert len(load_stints_json(rdir / "stints.json")) > 40
    assert len(load_pits_json(rdir / "pit.json")) > 30
    assert len(load_race_control_json(rdir / "race_control.json")) > 50
    assert len(load_weather_json(rdir / "weather.json")) > 100
    assert len(load_drivers_json(rdir / "drivers.json")) >= 20


def test_raw_stint_schema_drops_future_lap_end() -> None:
    stint = RawStintPayload.model_validate(
        {
            "driver_number": 81,
            "stint_number": 1,
            "lap_start": 1,
            "lap_end": 14,
            "compound": "SOFT",
            "tyre_age_at_start": 3,
        }
    )
    assert stint.driver_number == 81
    assert not hasattr(stint, "lap_end")


def test_malformed_lap_payload_rejected_at_edge() -> None:
    with pytest.raises(ValidationError):
        RawLapPayload.model_validate(
            {
                "driver_number": 0,  # invalid (<1)
                "lap_number": 1,
                "lap_duration": 95.0,
            }
        )
    with pytest.raises(ValidationError):
        RawLapPayload.model_validate(
            {
                "driver_number": 1,
                "lap_number": 5,
                "lap_duration": -10.0,  # invalid (<=0)
            }
        )


def test_race_snapshot_rejects_nan_bad_probs_and_extra_fields() -> None:
    valid_car = CarSnapshot(
        driver_number=81,
        driver_code="PIA",
        team_name="McLaren",
        lap_number=10,
        live_position=1,
        pit_corrected_position=1,
        stops_completed=0,
        compound="SOFT",
        tyre_age=12,
        gap_to_leader_s=0.0,
        gap_ahead_s=30.0,
        unserved_penalty_s=0.0,
        pit_next_lap_prob=0.25,
    )
    snap = RaceSnapshot(
        session_key=10014,
        year=2025,
        circuit="Sakhir",
        as_of_ts=1744557600.0,
        leader_lap=10,
        total_laps=57,
        track_status="GREEN",
        track_temp=34.5,
        rainfall=0,
        cars=[valid_car],
    )
    assert '"driver_code":"PIA"' in snap.to_json_str()

    # Probability > 1.0 rejected
    with pytest.raises(ValidationError):
        CarSnapshot.model_validate({**valid_car.model_dump(), "pit_next_lap_prob": 1.2})

    # NaN rejected
    with pytest.raises(ValidationError):
        CarSnapshot.model_validate({**valid_car.model_dump(), "gap_ahead_s": math.nan})

    # Unknown extra field rejected (extra="forbid")
    with pytest.raises(ValidationError):
        RaceSnapshot.model_validate({**snap.model_dump(), "unexpected_field": 123})


def test_resolve_pit_compounds_handles_same_lap_and_delayed_openf1_stints() -> None:
    # Pattern 1 (e.g. Melbourne/Montreal): Stint 2 starts ON pit lap 34.
    stints_same_lap = [
        RawStintPayload.model_validate(
            {
                "driver_number": 4,
                "stint_number": 1,
                "lap_start": 4,
                "compound": "INTERMEDIATE",
                "tyre_age_at_start": 0,
            }
        ),
        RawStintPayload.model_validate(
            {"driver_number": 4, "stint_number": 2, "lap_start": 34, "compound": "HARD"}
        ),
    ]
    c_before, c_after, age_before = resolve_pit_compounds(stints_same_lap, 34)
    assert c_before == "INTERMEDIATE"
    assert c_after == "HARD"
    assert age_before == 29

    # Pattern 2 (e.g. Miami 2025): Pit logged on L29, OpenF1 starts Stint 2 on L33.
    stints_delayed = [
        RawStintPayload.model_validate(
            {
                "driver_number": 81,
                "stint_number": 1,
                "lap_start": 1,
                "compound": "MEDIUM",
                "tyre_age_at_start": 0,
            }
        ),
        RawStintPayload.model_validate(
            {"driver_number": 81, "stint_number": 2, "lap_start": 33, "compound": "HARD"}
        ),
    ]
    c_before2, c_after2, age_before2 = resolve_pit_compounds(stints_delayed, 29)
    assert c_before2 == "MEDIUM"
    assert c_after2 == "HARD"
    assert age_before2 == 28
