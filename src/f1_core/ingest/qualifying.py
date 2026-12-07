"""OpenF1 Qualifying, real GPS /location, and 20Hz /car_data ingestion with Pydantic v2 schemas."""

from __future__ import annotations

import json
import time
from datetime import datetime, timedelta
from pathlib import Path

import httpx
from pydantic import BaseModel, ConfigDict, Field, TypeAdapter

from f1_core.ingest.fetch import BASE_URL, _get_bytes

DEFAULT_QUALI_DIR = Path(__file__).resolve().parents[3] / "data" / "qualifying"


class QualiDriver(BaseModel):
    """Driver metadata for a Qualifying session."""

    model_config = ConfigDict(frozen=True, extra="ignore")

    driver_number: int = Field(ge=1)
    name_acronym: str = Field(default="UNK")
    full_name: str = Field(default="")
    team_name: str = Field(default="Unknown")
    team_colour: str | None = None


class QualiLap(BaseModel):
    """Single Qualifying lap record from OpenF1 /laps."""

    model_config = ConfigDict(frozen=True, extra="ignore")

    driver_number: int = Field(ge=1)
    lap_number: int = Field(ge=1)
    date_start: str | None = None
    lap_duration: float | None = None
    duration_sector_1: float | None = None
    duration_sector_2: float | None = None
    duration_sector_3: float | None = None
    is_pit_out_lap: bool = False
    st_speed: float | None = None


class QualiStint(BaseModel):
    """Qualifying tyre stint record from OpenF1 /stints."""

    model_config = ConfigDict(frozen=True, extra="ignore")

    driver_number: int = Field(ge=1)
    stint_number: int = Field(ge=1)
    lap_start: int | None = None
    lap_end: int | None = None
    compound: str | None = None
    tyre_age_at_start: int | None = None


class QualiWeather(BaseModel):
    """Qualifying track/air weather sample."""

    model_config = ConfigDict(frozen=True, extra="ignore")

    date: str
    track_temperature: float | None = None
    air_temperature: float | None = None
    humidity: float | None = None
    rainfall: int | None = 0


class GpsSample(BaseModel):
    """High-rate 3D GPS coordinate from OpenF1 /location."""

    model_config = ConfigDict(frozen=True, extra="ignore")

    date: str
    driver_number: int
    x: float
    y: float
    z: float


class CarTelemetrySample(BaseModel):
    """High-rate car telemetry sample from OpenF1 /car_data."""

    model_config = ConfigDict(frozen=True, extra="ignore")

    date: str
    driver_number: int
    speed: float = 0.0
    throttle: float = 0.0
    brake: float = 0.0
    rpm: float = 0.0
    n_gear: int = 0
    drs: int = 0


class DriverLapTelemetry(BaseModel):
    """Paired GPS location and car_data telemetry for one driver's fastest lap."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    driver_number: int
    driver_code: str
    team_name: str
    lap_number: int
    lap_duration: float
    date_start: str
    sector_1: float | None = None
    sector_2: float | None = None
    sector_3: float | None = None
    location: list[GpsSample]
    car_data: list[CarTelemetrySample]


class QualiSessionMeta(BaseModel):
    """Metadata header for a cached Qualifying session."""

    model_config = ConfigDict(frozen=True, extra="ignore")

    slug: str
    session_key: int
    year: int
    circuit: str
    date_start: str
    date_end: str


class QualiSessionData(BaseModel):
    """Complete loaded Qualifying session + top-2 telemetry traces."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    meta: QualiSessionMeta
    drivers: list[QualiDriver]
    laps: list[QualiLap]
    stints: list[QualiStint]
    weather: list[QualiWeather]
    top_telemetry: list[DriverLapTelemetry]


_DRIVER_ADAPTER: TypeAdapter[list[QualiDriver]] = TypeAdapter(list[QualiDriver])
_LAP_ADAPTER: TypeAdapter[list[QualiLap]] = TypeAdapter(list[QualiLap])
_STINT_ADAPTER: TypeAdapter[list[QualiStint]] = TypeAdapter(list[QualiStint])
_WEATHER_ADAPTER: TypeAdapter[list[QualiWeather]] = TypeAdapter(list[QualiWeather])
_GPS_ADAPTER: TypeAdapter[list[GpsSample]] = TypeAdapter(list[GpsSample])
_CAR_ADAPTER: TypeAdapter[list[CarTelemetrySample]] = TypeAdapter(list[CarTelemetrySample])


def parse_iso_ts(raw: str) -> float:
    """Parse OpenF1 ISO-8601 timestamp string to POSIX seconds."""
    return datetime.fromisoformat(raw.replace("Z", "+00:00")).timestamp()


def _atomic_write_bytes(path: Path, data: bytes) -> None:
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_bytes(data)
    tmp.replace(path)


def fetch_qualifying_session(
    session_key: int,
    slug: str,
    year: int,
    circuit: str,
    date_start: str,
    date_end: str,
    quali_dir: Path = DEFAULT_QUALI_DIR,
    delay_s: float = 0.6,
) -> Path:
    """Idempotently cache Qualifying laps, stints, drivers, weather, and top-2 Q3 telemetry."""
    out_dir = quali_dir / slug
    out_dir.mkdir(parents=True, exist_ok=True)
    meta_path = out_dir / "meta.json"
    if not meta_path.exists():
        meta = QualiSessionMeta(
            slug=slug,
            session_key=session_key,
            year=year,
            circuit=circuit,
            date_start=date_start,
            date_end=date_end,
        )
        meta_path.write_text(meta.model_dump_json(indent=2), encoding="utf-8")

    with httpx.Client(
        base_url=BASE_URL,
        timeout=httpx.Timeout(connect=10.0, read=30.0, write=10.0, pool=10.0),
        headers={"User-Agent": "f1-core-pitwall/0.1"},
    ) as client:
        for ep in ("drivers", "laps", "stints", "weather"):
            ep_path = out_dir / f"{ep}.json"
            if not ep_path.exists() or ep_path.stat().st_size <= 2:
                raw = _get_bytes(client, f"/{ep}?session_key={session_key}")
                _atomic_write_bytes(ep_path, raw)
                time.sleep(delay_s)

        drivers = _DRIVER_ADAPTER.validate_json((out_dir / "drivers.json").read_bytes())
        laps = _LAP_ADAPTER.validate_json((out_dir / "laps.json").read_bytes())
        driver_by_num = {d.driver_number: d for d in drivers}

        best_by_driver: dict[int, QualiLap] = {}
        for lap in laps:
            if lap.lap_duration is None or lap.date_start is None or lap.is_pit_out_lap:
                continue
            prev = best_by_driver.get(lap.driver_number)
            if prev is None or (
                prev.lap_duration is not None and lap.lap_duration < prev.lap_duration
            ):
                best_by_driver[lap.driver_number] = lap

        ranked = sorted(
            best_by_driver.values(),
            key=lambda x: x.lap_duration if x.lap_duration is not None else 9999.0,
        )[:2]

        telem_path = out_dir / "top_telemetry.json"
        if not telem_path.exists() or telem_path.stat().st_size <= 2:
            traces: list[DriverLapTelemetry] = []
            for lap in ranked:
                if lap.date_start is None or lap.lap_duration is None:
                    continue
                t0 = datetime.fromisoformat(lap.date_start.replace("Z", "+00:00"))
                t_lo = (t0 - timedelta(seconds=1.0)).strftime("%Y-%m-%dT%H:%M:%S")
                t_hi = (t0 + timedelta(seconds=lap.lap_duration + 2.0)).strftime(
                    "%Y-%m-%dT%H:%M:%S"
                )
                loc_raw = _get_bytes(
                    client,
                    f"/location?session_key={session_key}&driver_number={lap.driver_number}"
                    f"&date>={t_lo}&date<={t_hi}",
                )
                time.sleep(delay_s)
                car_raw = _get_bytes(
                    client,
                    f"/car_data?session_key={session_key}&driver_number={lap.driver_number}"
                    f"&date>={t_lo}&date<={t_hi}",
                )
                time.sleep(delay_s)
                drv = driver_by_num.get(lap.driver_number)
                traces.append(
                    DriverLapTelemetry(
                        driver_number=lap.driver_number,
                        driver_code=drv.name_acronym if drv else f"D{lap.driver_number}",
                        team_name=drv.team_name if drv else "Unknown",
                        lap_number=lap.lap_number,
                        lap_duration=lap.lap_duration,
                        date_start=lap.date_start,
                        sector_1=lap.duration_sector_1,
                        sector_2=lap.duration_sector_2,
                        sector_3=lap.duration_sector_3,
                        location=_GPS_ADAPTER.validate_json(loc_raw),
                        car_data=_CAR_ADAPTER.validate_json(car_raw),
                    )
                )
            telem_path.write_text(
                json.dumps([t.model_dump() for t in traces]),
                encoding="utf-8",
            )
    return out_dir


def load_qualifying_session(slug: str, quali_dir: Path = DEFAULT_QUALI_DIR) -> QualiSessionData:
    """Load a cached Qualifying session and top-2 telemetry traces from disk."""
    base = quali_dir / slug
    if not (base / "meta.json").is_file():
        raise FileNotFoundError(f"Cached qualifying session '{slug}' not found in {quali_dir}")
    meta = QualiSessionMeta.model_validate_json((base / "meta.json").read_bytes())
    drivers = _DRIVER_ADAPTER.validate_json((base / "drivers.json").read_bytes())
    laps = _LAP_ADAPTER.validate_json((base / "laps.json").read_bytes())
    stints = _STINT_ADAPTER.validate_json((base / "stints.json").read_bytes())
    weather = _WEATHER_ADAPTER.validate_json((base / "weather.json").read_bytes())
    telem_adapter: TypeAdapter[list[DriverLapTelemetry]] = TypeAdapter(list[DriverLapTelemetry])
    top_telemetry = (
        telem_adapter.validate_json((base / "top_telemetry.json").read_bytes())
        if (base / "top_telemetry.json").is_file()
        else []
    )
    return QualiSessionData(
        meta=meta,
        drivers=drivers,
        laps=laps,
        stints=stints,
        weather=weather,
        top_telemetry=top_telemetry,
    )


def discover_qualifying_sessions(quali_dir: Path = DEFAULT_QUALI_DIR) -> list[QualiSessionMeta]:
    """List all cached Qualifying sessions sorted by year and slug."""
    if not quali_dir.is_dir():
        return []
    metas: list[QualiSessionMeta] = []
    for child in sorted(quali_dir.iterdir()):
        meta_path = child / "meta.json"
        if child.is_dir() and meta_path.is_file():
            metas.append(QualiSessionMeta.model_validate_json(meta_path.read_bytes()))
    return metas
