"""Tests for deterministic pit-stop inference on 2023 races with empty pit.json."""

from __future__ import annotations

from pathlib import Path

from f1_core.ingest.loader import build_event_stream, load_race
from f1_core.ingest.manifest import discover_cached_races

RECOVERED_2023_KEYS: tuple[int, ...] = (7779, 7787, 7953, 9070, 9078, 9094)


def test_discover_and_load_recovered_2023_races() -> None:
    data_dir = Path(__file__).resolve().parents[1] / "data"
    if not data_dir.is_dir():
        return

    specs = discover_cached_races(data_dir, require_pits=True)
    by_key = {s.session_key: s for s in specs}
    assert len(specs) == 92
    assert sum(1 for s in specs if s.split == "train_2024") == 46
    assert sum(1 for s in specs if s.split == "holdout_2025") == 24
    assert sum(1 for s in specs if s.split == "reg_shift_2026") == 22

    for sk in RECOVERED_2023_KEYS:
        assert sk in by_key
        race = load_race(by_key[sk], data_dir)
        assert len(race.pits) > 15
        for p in race.pits:
            assert 12.0 <= p.lane_duration <= 40.0
            assert p.lap_number >= 1
            assert p.compound_before != "UNKNOWN"
            assert p.compound_after != "UNKNOWN"
        stream = build_event_stream(race, data_dir)
        timestamps = [ev.event_ts for ev in stream]
        assert timestamps == sorted(timestamps)
