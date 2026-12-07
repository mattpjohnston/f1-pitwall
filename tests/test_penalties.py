"""Causal FIA race-control penalty tracker tests (time, stop/go, and drive-through)."""

from __future__ import annotations

from pathlib import Path

import pytest

from f1_core.core.events import LapEvent, RaceControlEvent
from f1_core.core.penalties import CausalPenaltyTracker
from f1_core.ingest.loader import build_event_stream, load_race
from f1_core.ingest.manifest import RACES

DATA_DIR = Path(__file__).resolve().parents[1] / "data"


@pytest.mark.skipif(
    not (DATA_DIR / "2025_10014_Sakhir" / "laps.json").exists(),
    reason="Local OpenF1 snapshot cache not present in CI",
)
def test_bahrain_2025_norris_penalty_detected_causally_before_pit() -> None:
    """Real regression check: NOR (#4) 5s penalty is active before L10 pit and clears after pit."""
    spec = next(r for r in RACES if r.session_key == 10014)
    race = load_race(spec, DATA_DIR)
    stream = build_event_stream(race, DATA_DIR)

    for i in range(len(stream) - 1):
        assert stream[i].event_ts <= stream[i + 1].event_ts

    tracker = CausalPenaltyTracker()
    nor_l9_pen: float | None = None
    nor_l12_pen: float | None = None
    nor_l20_pen: float | None = None

    for ev in stream:
        tracker.observe(ev)
        if isinstance(ev, LapEvent) and ev.lap.driver_number == 4:
            if ev.lap.lap_number == 9:
                nor_l9_pen = tracker.unserved_seconds(4)
            elif ev.lap.lap_number == 12:
                nor_l12_pen = tracker.unserved_seconds(4)
            elif ev.lap.lap_number == 20:
                nor_l20_pen = tracker.unserved_seconds(4)

    assert nor_l9_pen == 5.0
    assert nor_l12_pen == 0.0
    assert nor_l20_pen == 0.0


def test_penalty_parser_ignores_noted_and_under_investigation() -> None:
    tracker = CausalPenaltyTracker()
    tracker.observe(
        RaceControlEvent(
            event_ts=100.0,
            lap_number=5,
            category="Other",
            flag="",
            message="PIT LANE INCIDENT INVOLVING CAR 3 (RIC) NOTED - FAILING TO SERVE TIME PENALTY",
        )
    )
    tracker.observe(
        RaceControlEvent(
            event_ts=110.0,
            lap_number=5,
            category="Other",
            flag="",
            message="FIA STEWARDS: UNDER INVESTIGATION - 5 SECOND TIME PENALTY FOR CAR 3 (RIC)",
        )
    )
    assert tracker.unserved_seconds(3) == 0.0

    tracker.observe(
        RaceControlEvent(
            event_ts=120.0,
            lap_number=6,
            category="Other",
            flag="",
            message="FIA STEWARDS: 10 SECOND TIME PENALTY FOR CAR 3 (RIC) - CAUSING A COLLISION",
        )
    )
    assert tracker.unserved_seconds(3) == 10.0


def test_penalty_tracker_handles_drive_through_lifecycle() -> None:
    """Drive-through penalties are tracked without adding box seconds and clear when served."""
    tracker = CausalPenaltyTracker()
    tracker.observe(
        RaceControlEvent(
            event_ts=500.0,
            lap_number=32,
            category="Other",
            flag="",
            message=(
                "FIA STEWARDS: DRIVE THROUGH PENALTY FOR CAR 63 (RUS) - "
                "LEAVING THE TRACK AND GAINING AN ADVANTAGE"
            ),
        )
    )
    assert tracker.has_unserved_drive_through(63) is True
    assert tracker.unserved_seconds(63) == 0.0
    assert len(tracker.active_penalties(63)) == 1
    assert tracker.active_penalties(63)[0].kind == "DRIVE_THROUGH"

    tracker.observe(
        RaceControlEvent(
            event_ts=700.0,
            lap_number=35,
            category="Other",
            flag="",
            message=(
                "FIA STEWARDS: PENALTY SERVED - DRIVE THROUGH PENALTY FOR CAR 63 (RUS) - "
                "LEAVING THE TRACK AND GAINING AN ADVANTAGE"
            ),
        )
    )
    assert tracker.has_unserved_drive_through(63) is False
    assert tracker.active_penalties(63) == ()
