"""Pure chronological event contract for offline replay and live feeds.

Both historical JSON archives and future live OpenF1 streams adapt into this single
event union so the core strategy engine stays 100% I/O-agnostic and causal.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

from f1_core.core.types import LapRecord, PitStopRecord


@dataclass(frozen=True)
class LapEvent:
    event_ts: float
    lap: LapRecord
    kind: Literal["lap"] = "lap"


@dataclass(frozen=True)
class PitEvent:
    event_ts: float
    pit: PitStopRecord
    kind: Literal["pit"] = "pit"


@dataclass(frozen=True)
class WeatherEvent:
    event_ts: float
    track_temp: float
    air_temp: float
    rainfall: int
    wind_speed: float
    kind: Literal["weather"] = "weather"


@dataclass(frozen=True)
class RaceControlEvent:
    event_ts: float
    lap_number: int | None
    category: str
    flag: str
    message: str
    kind: Literal["race_control"] = "race_control"


RaceEvent = LapEvent | PitEvent | WeatherEvent | RaceControlEvent

EVENT_KIND_ORDER: dict[str, int] = {
    "race_control": 0,
    "weather": 1,
    "pit": 2,
    "lap": 3,
}
