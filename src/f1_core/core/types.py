"""Pure, I/O-agnostic F1 domain dataclasses shared across core, ingest, models, and sim."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Literal

SplitName = Literal["train_2024", "holdout_2025", "reg_shift_2026"]
Compound = Literal["SOFT", "MEDIUM", "HARD", "INTERMEDIATE", "WET", "UNKNOWN"]
DRY_COMPOUNDS: frozenset[str] = frozenset({"SOFT", "MEDIUM", "HARD"})
WET_COMPOUNDS: frozenset[str] = frozenset({"INTERMEDIATE", "WET"})


@dataclass(frozen=True)
class RaceSpec:
    session_key: int
    year: int
    circuit: str
    date: str
    split: SplitName
    notes: str = ""


@dataclass(frozen=True)
class LapRecord:
    session_key: int
    year: int
    circuit: str
    driver_number: int
    driver_code: str
    team_name: str
    lap_number: int
    start_ts: float
    finish_ts: float
    lap_duration: float
    stint_number: int
    compound: str
    stint_lap: int
    tyre_age: int
    is_pit_in: bool
    is_pit_out: bool
    is_neutralized: bool
    is_clean: bool
    gap_ahead_start: float
    gap_ahead_finish: float
    track_temp: float
    air_temp: float
    rainfall: int
    race_position_finish: int
    duration_s1: float | None = None
    duration_s2: float | None = None
    duration_s3: float | None = None
    i1_speed: float | None = None
    i2_speed: float | None = None
    st_speed: float | None = None


@dataclass(frozen=True)
class PitStopRecord:
    session_key: int
    year: int
    circuit: str
    driver_number: int
    driver_code: str
    lap_number: int
    pit_ts: float
    lane_duration: float
    stop_duration: float | None
    is_neutralized: bool
    compound_before: str
    compound_after: str
    tyre_age_before: int


@dataclass(frozen=True)
class NeutralizedInterval:
    kind: Literal["SC", "VSC", "RED"]
    start_ts: float
    end_ts: float


@dataclass
class RaceData:
    spec: RaceSpec
    total_laps: int
    laps: list[LapRecord] = field(default_factory=list)
    pits: list[PitStopRecord] = field(default_factory=list)
    neutralized: list[NeutralizedInterval] = field(default_factory=list)
    has_rain: bool = False
    median_clean_lap: float = 90.0

    @property
    def circuit(self) -> str:
        return self.spec.circuit
