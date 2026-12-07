"""StrategyEngine event replay and RaceSnapshot position calculation tests."""

from __future__ import annotations

from pathlib import Path

import pytest

from f1_core.core.events import LapEvent
from f1_core.core.snapshot import compute_pit_corrected_positions
from f1_core.engine import StrategyEngine
from f1_core.ingest.loader import build_event_stream, load_race
from f1_core.ingest.manifest import RACES
from f1_core.models.pace_bayes import fit_priors

DATA_DIR = Path(__file__).resolve().parents[1] / "data"


def test_pit_corrected_positions_accounts_for_stops_and_penalties() -> None:
    ranks = compute_pit_corrected_positions(
        [
            (1, 20, 1000.0, 0, 0.0),
            (2, 20, 1015.0, 1, 0.0),
            (3, 20, 1012.0, 1, 5.0),
        ],
        pit_loss_s=22.0,
    )
    assert ranks == {2: 1, 3: 2, 1: 3}


@pytest.mark.skipif(
    not (DATA_DIR / "2025_10014_Sakhir" / "laps.json").exists(),
    reason="Local OpenF1 snapshot cache not present in CI",
)
def test_strategy_engine_emits_validated_bahrain_2025_snapshot_with_penalty() -> None:
    train_races = [load_race(r, DATA_DIR) for r in RACES if r.session_key == 9472]
    priors = fit_priors(train_races)
    spec = next(r for r in RACES if r.session_key == 10014)
    race = load_race(spec, DATA_DIR)
    stream = build_event_stream(race, DATA_DIR)

    engine = StrategyEngine(priors)
    engine.reset(spec.session_key, spec.year, spec.circuit, race.total_laps)

    snap_l9 = None
    for ev in stream:
        engine.observe(ev)
        if isinstance(ev, LapEvent) and ev.lap.driver_number == 4 and ev.lap.lap_number == 9:
            snap_l9 = engine.snapshot()
            break

    assert snap_l9 is not None
    assert snap_l9.leader_lap >= 9
    assert len(snap_l9.cars) >= 18
    nor = next(c for c in snap_l9.cars if c.driver_number == 4)
    assert nor.unserved_penalty_s == 5.0
    assert nor.deg_slope_mean is not None
    assert nor.pred_lap_h5_s is not None
    assert nor.pred_lap_h5_hw80_s is not None
    assert '"driver_code":"NOR"' in snap_l9.to_json_str()
