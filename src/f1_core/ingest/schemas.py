"""Pydantic v2 runtime edge schemas for external OpenF1 JSON payloads.

All untrusted JSON files/responses are validated once at the ingestion boundary via
`TypeAdapter(...).validate_json(...)` (Rust-backed pydantic-core). Internal modeling
loops consume the resulting typed records without repeating runtime guards.
"""

from __future__ import annotations

from datetime import datetime
from pathlib import Path

from pydantic import BaseModel, ConfigDict, Field, TypeAdapter


class _OpenF1Model(BaseModel):
    model_config = ConfigDict(frozen=True, extra="ignore")


class RawLapPayload(_OpenF1Model):
    driver_number: int = Field(ge=1, le=99)
    lap_number: int = Field(ge=1)
    date_start: datetime | None = None
    lap_duration: float | None = Field(default=None, gt=0.0)
    duration_sector_1: float | None = Field(default=None, gt=0.0)
    duration_sector_2: float | None = Field(default=None, gt=0.0)
    duration_sector_3: float | None = Field(default=None, gt=0.0)
    i1_speed: float | None = Field(default=None, ge=0.0)
    i2_speed: float | None = Field(default=None, ge=0.0)
    st_speed: float | None = Field(default=None, ge=0.0)
    is_pit_out_lap: bool = False


class RawStintPayload(_OpenF1Model):
    driver_number: int = Field(ge=1, le=99)
    stint_number: int = Field(default=1, ge=1)
    lap_start: int | None = Field(default=1, ge=1)
    compound: str | None = None
    tyre_age_at_start: int | None = Field(default=0, ge=0)
    # Note: OpenF1 also sends lap_end, which is intentionally NOT modeled here so
    # future stint length can never enter causal pipelines.


class RawPitPayload(_OpenF1Model):
    driver_number: int = Field(ge=1, le=99)
    lap_number: int = Field(ge=1)
    date: datetime | None = None
    lane_duration: float | None = Field(default=None, gt=0.0)
    pit_duration: float | None = Field(default=None, gt=0.0)
    stop_duration: float | None = Field(default=None, gt=0.0)


class RawRaceControlPayload(_OpenF1Model):
    date: datetime | None = None
    lap_number: int | None = Field(default=None, ge=0)
    category: str | None = None
    flag: str | None = None
    message: str | None = None


class RawWeatherPayload(_OpenF1Model):
    date: datetime | None = None
    track_temperature: float = Field(default=30.0, ge=-20.0, le=90.0)
    air_temperature: float = Field(default=22.0, ge=-20.0, le=70.0)
    rainfall: int = Field(default=0, ge=0, le=1)
    wind_speed: float = Field(default=0.0, ge=0.0)


class RawDriverPayload(_OpenF1Model):
    driver_number: int = Field(ge=1, le=99)
    name_acronym: str | None = None
    team_name: str | None = None


class RawPracticeMetaPayload(_OpenF1Model):
    session_key: int = Field(ge=1)
    session_name: str = Field(min_length=1)


class RawSessionPayload(_OpenF1Model):
    session_key: int = Field(ge=1)
    meeting_key: int | None = None
    session_name: str = ""
    session_type: str = ""
    circuit_short_name: str = ""
    country_name: str = ""
    location: str = ""
    year: int = Field(default=2026, ge=2018, le=2040)
    date_start: datetime | None = None
    date_end: datetime | None = None


class RawPositionPayload(_OpenF1Model):
    driver_number: int = Field(ge=1, le=99)
    position: int = Field(ge=1, le=30)
    date: datetime


_LAP_LIST_ADAPTER: TypeAdapter[list[RawLapPayload]] = TypeAdapter(list[RawLapPayload])
_STINT_LIST_ADAPTER: TypeAdapter[list[RawStintPayload]] = TypeAdapter(list[RawStintPayload])
_PIT_LIST_ADAPTER: TypeAdapter[list[RawPitPayload]] = TypeAdapter(list[RawPitPayload])
_RC_LIST_ADAPTER: TypeAdapter[list[RawRaceControlPayload]] = TypeAdapter(
    list[RawRaceControlPayload]
)
_WEATHER_LIST_ADAPTER: TypeAdapter[list[RawWeatherPayload]] = TypeAdapter(list[RawWeatherPayload])
_DRIVER_LIST_ADAPTER: TypeAdapter[list[RawDriverPayload]] = TypeAdapter(list[RawDriverPayload])
_SESSION_LIST_ADAPTER: TypeAdapter[list[RawSessionPayload]] = TypeAdapter(list[RawSessionPayload])
_POSITION_LIST_ADAPTER: TypeAdapter[list[RawPositionPayload]] = TypeAdapter(
    list[RawPositionPayload]
)


def validate_laps_json(raw: bytes) -> list[RawLapPayload]:
    return _LAP_LIST_ADAPTER.validate_json(raw)


def validate_stints_json(raw: bytes) -> list[RawStintPayload]:
    return _STINT_LIST_ADAPTER.validate_json(raw)


def validate_pits_json(raw: bytes) -> list[RawPitPayload]:
    return _PIT_LIST_ADAPTER.validate_json(raw)


def validate_race_control_json(raw: bytes) -> list[RawRaceControlPayload]:
    return _RC_LIST_ADAPTER.validate_json(raw)


def validate_weather_json(raw: bytes) -> list[RawWeatherPayload]:
    return _WEATHER_LIST_ADAPTER.validate_json(raw)


def validate_drivers_json(raw: bytes) -> list[RawDriverPayload]:
    return _DRIVER_LIST_ADAPTER.validate_json(raw)


def validate_sessions_json(raw: bytes) -> list[RawSessionPayload]:
    return _SESSION_LIST_ADAPTER.validate_json(raw)


def validate_positions_json(raw: bytes) -> list[RawPositionPayload]:
    return _POSITION_LIST_ADAPTER.validate_json(raw)


def load_laps_json(path: Path) -> list[RawLapPayload]:
    return _LAP_LIST_ADAPTER.validate_json(path.read_bytes())


def load_stints_json(path: Path) -> list[RawStintPayload]:
    return _STINT_LIST_ADAPTER.validate_json(path.read_bytes())


def load_pits_json(path: Path) -> list[RawPitPayload]:
    return _PIT_LIST_ADAPTER.validate_json(path.read_bytes())


def load_race_control_json(path: Path) -> list[RawRaceControlPayload]:
    return _RC_LIST_ADAPTER.validate_json(path.read_bytes())


def load_weather_json(path: Path) -> list[RawWeatherPayload]:
    return _WEATHER_LIST_ADAPTER.validate_json(path.read_bytes())


def load_drivers_json(path: Path) -> list[RawDriverPayload]:
    return _DRIVER_LIST_ADAPTER.validate_json(path.read_bytes())


def load_practice_meta_json(path: Path) -> RawPracticeMetaPayload:
    return RawPracticeMetaPayload.model_validate_json(path.read_bytes())
