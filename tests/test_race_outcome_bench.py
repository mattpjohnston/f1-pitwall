"""Tests for end-to-end race-outcome benchmark ground-truth extraction and scoring."""

from __future__ import annotations

import json
from pathlib import Path

from f1_core.core.types import LapRecord, PitStopRecord, RaceData, RaceSpec
from f1_core.eval.race_outcome_bench import (
    _CarPrediction,
    _RaceCheckpointPrediction,
    _score_predictions,
    extract_actual_finish_order,
    extract_actual_remaining_stops,
)
from f1_core.ingest.loader import load_race


def _make_lap(
    driver_number: int,
    code: str,
    lap_number: int,
    start_ts: float,
    lap_duration: float,
    stint_number: int = 1,
) -> LapRecord:
    return LapRecord(
        session_key=99999,
        year=2024,
        circuit="TestCircuit",
        driver_number=driver_number,
        driver_code=code,
        team_name="TeamTest",
        lap_number=lap_number,
        start_ts=start_ts,
        finish_ts=start_ts + lap_duration,
        lap_duration=lap_duration,
        stint_number=stint_number,
        compound="MEDIUM" if stint_number == 1 else "HARD",
        stint_lap=lap_number,
        tyre_age=lap_number - 1,
        is_pit_in=False,
        is_pit_out=False,
        is_neutralized=False,
        is_clean=True,
        gap_ahead_start=2.0,
        gap_ahead_finish=2.0,
        track_temp=30.0,
        air_temp=22.0,
        rainfall=0,
        race_position_finish=1,
    )


def test_extract_actual_finish_order_and_remaining_stops(tmp_path: Path) -> None:
    spec = RaceSpec(
        session_key=99999,
        year=2024,
        circuit="TestCircuit",
        date="2024-06-01",
        split="train_2024",
    )
    laps: list[LapRecord] = []
    for ln in range(1, 11):
        laps.append(_make_lap(1, "AAA", ln, 1000.0 + (ln - 1) * 90.0, 90.0, 1 if ln <= 5 else 2))
        laps.append(_make_lap(2, "BBB", ln, 1001.0 + (ln - 1) * 90.0, 90.0, 1 if ln <= 7 else 2))
        if ln <= 9:
            laps.append(_make_lap(3, "CCC", ln, 1002.0 + (ln - 1) * 91.0, 91.0, 1))

    pits = [
        PitStopRecord(
            session_key=99999,
            year=2024,
            circuit="TestCircuit",
            driver_number=1,
            driver_code="AAA",
            lap_number=5,
            pit_ts=1450.0,
            lane_duration=22.0,
            stop_duration=2.5,
            is_neutralized=False,
            compound_before="MEDIUM",
            compound_after="HARD",
            tyre_age_before=4,
        ),
        PitStopRecord(
            session_key=99999,
            year=2024,
            circuit="TestCircuit",
            driver_number=2,
            driver_code="BBB",
            lap_number=7,
            pit_ts=1631.0,
            lane_duration=22.0,
            stop_duration=2.6,
            is_neutralized=False,
            compound_before="MEDIUM",
            compound_after="HARD",
            tyre_age_before=6,
        ),
    ]
    race = RaceData(spec=spec, total_laps=10, laps=laps, pits=pits)

    order = extract_actual_finish_order(race)
    assert order == {1: 1, 2: 2, 3: 3}

    # With pits populated
    rem_5 = extract_actual_remaining_stops(race, decision_lap=5)
    assert rem_5 == {1: 0, 2: 1, 3: 0}

    # With empty pits -> inferred from stint transitions
    race_no_pits = RaceData(spec=spec, total_laps=10, laps=laps, pits=[])
    assert extract_actual_remaining_stops(race_no_pits, decision_lap=5) == {1: 0, 2: 1, 3: 0}

    # results.json override when >= 10 drivers present
    rdir = tmp_path / "2024_99999_TestCircuit"
    rdir.mkdir(parents=True)
    res_rows = [{"driver_number": i, "position": i} for i in range(1, 12)]
    (rdir / "results.json").write_text(json.dumps(res_rows), encoding="utf-8")
    order_res = extract_actual_finish_order(race, data_dir=tmp_path)
    assert order_res[1] == 1
    assert order_res[11] == 11


def test_cached_2025_known_winners() -> None:
    data_dir = Path(__file__).resolve().parents[1] / "data"
    sakhir = data_dir / "2025_10014_Sakhir"
    silverstone = data_dir / "2025_9947_Silverstone"
    if not sakhir.is_dir() or not silverstone.is_dir():
        return

    r_sak = load_race(
        RaceSpec(10014, 2025, "Sakhir", "2025-04-13", "holdout_2025"),
        data_dir,
    )
    ord_sak = extract_actual_finish_order(r_sak, data_dir)
    assert ord_sak[81] == 1  # PIA won 2025 Bahrain GP

    r_sil = load_race(
        RaceSpec(9947, 2025, "Silverstone", "2025-07-06", "holdout_2025"),
        data_dir,
    )
    ord_sil = extract_actual_finish_order(r_sil, data_dir)
    assert ord_sil[4] == 1  # NOR won 2025 British GP


def test_score_predictions_metrics() -> None:
    rp = _RaceCheckpointPrediction(
        race_label="2025_Test",
        year=2025,
        circuit="Test",
        split="holdout_2025",
        checkpoint_label="50%",
        decision_lap=25,
        total_laps=50,
        actual_winner_dn=1,
        actual_winner_code="AAA",
        cars=[
            _CarPrediction(1, "AAA", 0.7, 0.95, 0.99, 1.2, 1.0, 1, 1),
            _CarPrediction(2, "BBB", 0.2, 0.75, 0.95, 2.1, 1.0, 2, 1),
            _CarPrediction(3, "CCC", 0.1, 0.45, 0.85, 3.0, 0.0, 3, 0),
        ],
    )
    summary, per_race = _score_predictions("TestModel", "holdout_2025", "50%", [rp])
    assert summary.winner_top1_acc == 1.0
    assert summary.kendall_tau == 1.0
    assert summary.spearman_rho == 1.0
    assert summary.expected_stops_mae == 0.0
    assert "2025_Test" in per_race
