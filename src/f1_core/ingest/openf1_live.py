"""Live Race Day OpenF1 session discovery, OAuth2 token handling, and incremental normalization.

OpenF1 free tier serves historical sessions (2023+) and restricts unauthenticated access
during active FIA sessions (~30 min before start to ~30 min after end) with HTTP 401/403.
When OPENF1_USERNAME and OPENF1_PASSWORD (or OPENF1_ACCESS_TOKEN) are configured, this module
authenticates via OpenF1's OAuth2 token endpoint and streams causal lap events live.
Without credentials during a live GP, it reports `state="live_auth_required"` honestly.
"""

from __future__ import annotations

import os
import time
from collections import deque
from datetime import UTC, datetime, timedelta
from typing import Literal

import httpx
from pydantic import BaseModel, ConfigDict

from f1_core.core.events import (
    EVENT_KIND_ORDER,
    LapEvent,
    PitEvent,
    RaceControlEvent,
    RaceEvent,
    WeatherEvent,
)
from f1_core.core.snapshot import TrackStatus, classify_track_status_event
from f1_core.core.types import WET_COMPOUNDS, LapRecord, PitStopRecord
from f1_core.ingest.schemas import (
    RawDriverPayload,
    RawLapPayload,
    RawPitPayload,
    RawRaceControlPayload,
    RawSessionPayload,
    RawStintPayload,
    RawWeatherPayload,
    validate_drivers_json,
    validate_laps_json,
    validate_pits_json,
    validate_race_control_json,
    validate_sessions_json,
    validate_stints_json,
    validate_weather_json,
)

OPENF1_BASE_URL = "https://api.openf1.org/v1"
OPENF1_TOKEN_URL = "https://api.openf1.org/token"  # noqa: S105

CIRCUIT_SCHEDULED_LAPS: dict[str, int] = {
    "Sakhir": 57,
    "Jeddah": 50,
    "Melbourne": 58,
    "Suzuka": 53,
    "Shanghai": 56,
    "Miami": 57,
    "Imola": 63,
    "Monte Carlo": 78,
    "Monaco": 78,
    "Montreal": 70,
    "Barcelona": 66,
    "Catalunya": 66,
    "Spielberg": 71,
    "Silverstone": 52,
    "Spa-Francorchamps": 44,
    "Hungaroring": 70,
    "Zandvoort": 72,
    "Monza": 53,
    "Baku": 51,
    "Singapore": 62,
    "Austin": 56,
    "Mexico City": 71,
    "Interlagos": 71,
    "Las Vegas": 50,
    "Lusail": 57,
    "Yas Marina": 58,
    "Madring": 57,
}


class LiveSessionInfo(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    session_key: int
    year: int
    circuit: str
    country: str
    session_name: str
    session_type: str
    session_category: Literal["practice", "qualifying", "race"] = "race"
    date_start: str
    date_end: str | None = None
    scheduled_laps: int = 57


def classify_session_category(
    session_type: str, session_name: str
) -> Literal["practice", "qualifying", "race"]:
    joined = f"{session_type} {session_name}".lower()
    if "practice" in joined or "fp1" in joined or "fp2" in joined or "fp3" in joined:
        return "practice"
    if "qualif" in joined or "shootout" in joined:
        return "qualifying"
    return "race"


class LiveStatusResponse(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    state: Literal["live_active", "live_auth_required", "idle", "offline"]
    checked_at_utc: str
    openf1_authenticated: bool
    message: str
    active_session: LiveSessionInfo | None = None
    next_session: LiveSessionInfo | None = None
    latest_completed_session: LiveSessionInfo | None = None
    poll_interval_s: int = 4


def _to_session_info(raw: RawSessionPayload) -> LiveSessionInfo:
    circuit = raw.circuit_short_name or raw.location or "Unknown"
    return LiveSessionInfo(
        session_key=raw.session_key,
        year=raw.year,
        circuit=circuit,
        country=raw.country_name or "",
        session_name=raw.session_name or raw.session_type or "Session",
        session_type=raw.session_type or "",
        session_category=classify_session_category(raw.session_type or "", raw.session_name or ""),
        date_start=raw.date_start.isoformat() if raw.date_start else "",
        date_end=raw.date_end.isoformat() if raw.date_end else None,
        scheduled_laps=CIRCUIT_SCHEDULED_LAPS.get(circuit, 57),
    )


class OpenF1AuthManager:
    """Manages optional OpenF1 sponsor OAuth2 credentials."""

    def __init__(
        self,
        *,
        username: str | None = None,
        password: str | None = None,
        static_token: str | None = None,
    ) -> None:
        self._username = username if username is not None else os.environ.get("OPENF1_USERNAME")
        self._password = password if password is not None else os.environ.get("OPENF1_PASSWORD")
        self._static_token = (
            static_token if static_token is not None else os.environ.get("OPENF1_ACCESS_TOKEN")
        )
        self._cached_token: str | None = None
        self._expires_at_mono: float = 0.0

    @property
    def is_configured(self) -> bool:
        return bool(self._static_token or (self._username and self._password))

    async def get_headers(self, client: httpx.AsyncClient) -> dict[str, str]:
        if self._static_token is not None and self._static_token != "":
            return {"Authorization": f"Bearer {self._static_token}"}
        if (
            self._username is None
            or self._username == ""
            or self._password is None
            or self._password == ""
        ):
            return {}
        now = time.monotonic()
        if (
            self._cached_token is not None
            and self._cached_token != ""
            and now < self._expires_at_mono - 300.0
        ):
            return {"Authorization": f"Bearer {self._cached_token}"}
        resp = await client.post(
            OPENF1_TOKEN_URL,
            data={"username": self._username, "password": self._password},
            headers={"Content-Type": "application/x-www-form-urlencoded"},
        )
        if resp.status_code == 200:
            payload = resp.json()
            token = payload.get("access_token")
            expires_in = float(payload.get("expires_in", 3600))
            if isinstance(token, str) and token:
                self._cached_token = token
                self._expires_at_mono = now + max(60.0, expires_in)
                return {"Authorization": f"Bearer {token}"}
        return {}


class IncrementalRaceNormalizer:
    """Stateful causal normalizer turning live OpenF1 poll batches into ordered RaceEvents."""

    def __init__(
        self,
        *,
        session_key: int = 0,
        year: int = 2026,
        circuit: str = "Unknown",
    ) -> None:
        self.session_key = session_key
        self.year = year
        self.circuit = circuit
        self.drivers: dict[int, tuple[str, str]] = {}
        self._seen_laps: set[tuple[int, int]] = set()
        self._seen_pits: set[tuple[int, int]] = set()
        self._seen_rc: set[tuple[str, str]] = set()
        self._seen_weather: set[str] = set()
        self._stints_by_driver: dict[int, list[RawStintPayload]] = {}
        self._clean_window: deque[float] = deque(maxlen=60)
        self._crossings_by_lap: dict[int, list[tuple[float, int]]] = {}
        self._last_gap_by_driver: dict[int, float] = {}
        self._last_weather: tuple[float, float, int, float] = (30.0, 22.0, 0, 0.0)
        self._track_status: TrackStatus = "GREEN"
        self.max_lap: int = 0

    def ingest_drivers(self, rows: list[RawDriverPayload]) -> None:
        for row in rows:
            code = row.name_acronym or f"D{row.driver_number}"
            team = row.team_name or "Unknown"
            self.drivers[row.driver_number] = (code, team)

    def ingest_stints(self, rows: list[RawStintPayload]) -> None:
        by_drv: dict[int, list[RawStintPayload]] = {}
        for row in rows:
            by_drv.setdefault(row.driver_number, []).append(row)
        for drv, stints in by_drv.items():
            stints.sort(key=lambda s: (s.lap_start or 1, s.stint_number))
            self._stints_by_driver[drv] = stints

    def _lookup_stint(self, driver_number: int, lap_number: int) -> tuple[int, str, int, int]:
        stints = self._stints_by_driver.get(driver_number)
        if stints is None or len(stints) == 0:
            return 1, "MEDIUM", max(1, lap_number), max(0, lap_number - 1)
        active = stints[0]
        for s in stints:
            if (s.lap_start or 1) <= lap_number:
                active = s
            else:
                break
        comp = (active.compound or "MEDIUM").upper()
        lap_start = active.lap_start or 1
        stint_lap = max(1, lap_number - lap_start + 1)
        age = max(0, (active.tyre_age_at_start or 0) + (lap_number - lap_start))
        return active.stint_number, comp, stint_lap, age

    def ingest_batch(
        self,
        *,
        laps: list[RawLapPayload],
        pits: list[RawPitPayload],
        race_control: list[RawRaceControlPayload],
        weather: list[RawWeatherPayload],
    ) -> list[RaceEvent]:
        events: list[RaceEvent] = []

        for w in weather:
            if w.date is None:
                continue
            key = w.date.isoformat()
            if key in self._seen_weather:
                continue
            self._seen_weather.add(key)
            self._last_weather = (w.track_temperature, w.air_temperature, w.rainfall, w.wind_speed)
            events.append(
                WeatherEvent(
                    event_ts=w.date.timestamp(),
                    track_temp=w.track_temperature,
                    air_temp=w.air_temperature,
                    rainfall=w.rainfall,
                    wind_speed=w.wind_speed,
                )
            )

        for rc in race_control:
            if rc.date is None or rc.message is None or rc.message == "":
                continue
            key = (rc.date.isoformat(), rc.message)
            if key in self._seen_rc:
                continue
            self._seen_rc.add(key)
            flag = (rc.flag or "").upper()
            next_status = classify_track_status_event(
                rc.message.upper(), flag=flag, current=self._track_status
            )
            if next_status is not None:
                self._track_status = next_status
            events.append(
                RaceControlEvent(
                    event_ts=rc.date.timestamp(),
                    lap_number=rc.lap_number,
                    category=rc.category or "",
                    flag=flag,
                    message=rc.message,
                )
            )

        pit_in_laps: set[tuple[int, int]] = set()
        for p in pits:
            key = (p.driver_number, p.lap_number)
            pit_in_laps.add(key)
            if key in self._seen_pits:
                continue
            self._seen_pits.add(key)
            ts = p.date.timestamp() if p.date is not None else time.time()
            code, _ = self.drivers.get(p.driver_number, (f"D{p.driver_number}", "Unknown"))
            _, comp_before, _, age_before = self._lookup_stint(p.driver_number, p.lap_number)
            _, comp_after, _, _ = self._lookup_stint(p.driver_number, p.lap_number + 1)
            lane_dur = (
                p.lane_duration
                if p.lane_duration is not None
                else (p.pit_duration if p.pit_duration is not None else 22.0)
            )
            rec = PitStopRecord(
                session_key=self.session_key,
                year=self.year,
                circuit=self.circuit,
                driver_number=p.driver_number,
                driver_code=code,
                lap_number=p.lap_number,
                pit_ts=ts,
                lane_duration=lane_dur,
                stop_duration=p.stop_duration,
                is_neutralized=self._track_status in ("SC", "VSC", "RED"),
                compound_before=comp_before,
                compound_after=comp_after,
                tyre_age_before=age_before,
            )
            events.append(PitEvent(event_ts=ts, pit=rec))

        sorted_laps = sorted(
            laps,
            key=lambda r: (
                (r.date_start.timestamp() + (r.lap_duration or 0.0))
                if r.date_start is not None
                else float(r.lap_number * 100),
                r.driver_number,
            ),
        )

        for row in sorted_laps:
            if row.date_start is None or row.lap_duration is None or row.lap_duration <= 0.0:
                continue
            key = (row.driver_number, row.lap_number)
            if key in self._seen_laps:
                continue
            self._seen_laps.add(key)

            start_ts = row.date_start.timestamp()
            finish_ts = start_ts + row.lap_duration
            code, team = self.drivers.get(row.driver_number, (f"D{row.driver_number}", "Unknown"))
            stint_num, compound, stint_lap, tyre_age = self._lookup_stint(
                row.driver_number, row.lap_number
            )
            is_pit_in = key in pit_in_laps
            is_pit_out = bool(row.is_pit_out_lap)
            is_neut = self._track_status in ("SC", "VSC", "RED")

            prev_crossings = self._crossings_by_lap.setdefault(row.lap_number, [])
            gap_finish = 99.0
            for ts_other, drv_other in reversed(prev_crossings):
                if drv_other != row.driver_number and ts_other <= finish_ts:
                    gap_finish = max(0.0, finish_ts - ts_other)
                    break
            prev_crossings.append((finish_ts, row.driver_number))
            race_pos_finish = len(prev_crossings)
            gap_start = self._last_gap_by_driver.get(row.driver_number, gap_finish)
            self._last_gap_by_driver[row.driver_number] = gap_finish

            is_wet = compound in WET_COMPOUNDS or self._last_weather[2] > 0
            is_clean = (
                row.lap_number >= 2
                and not is_pit_in
                and not is_pit_out
                and not is_neut
                and not is_wet
                and row.lap_duration < 200.0
            )
            if is_clean and len(self._clean_window) >= 8:
                med = sorted(self._clean_window)[len(self._clean_window) // 2]
                if row.lap_duration > med * 1.07:
                    is_clean = False
            if is_clean:
                self._clean_window.append(row.lap_duration)

            self.max_lap = max(self.max_lap, row.lap_number)
            lap_rec = LapRecord(
                session_key=self.session_key,
                year=self.year,
                circuit=self.circuit,
                driver_number=row.driver_number,
                driver_code=code,
                team_name=team,
                lap_number=row.lap_number,
                start_ts=start_ts,
                finish_ts=finish_ts,
                lap_duration=row.lap_duration,
                stint_number=stint_num,
                compound=compound,
                stint_lap=stint_lap,
                tyre_age=tyre_age,
                is_pit_in=is_pit_in,
                is_pit_out=is_pit_out,
                is_neutralized=is_neut,
                is_clean=is_clean,
                gap_ahead_start=gap_start,
                gap_ahead_finish=gap_finish,
                track_temp=self._last_weather[0],
                air_temp=self._last_weather[1],
                rainfall=self._last_weather[2],
                race_position_finish=race_pos_finish,
                duration_s1=row.duration_sector_1,
                duration_s2=row.duration_sector_2,
                duration_s3=row.duration_sector_3,
                i1_speed=row.i1_speed,
                i2_speed=row.i2_speed,
                st_speed=row.st_speed,
            )
            events.append(LapEvent(event_ts=finish_ts, lap=lap_rec))

        events.sort(key=lambda ev: (ev.event_ts, EVENT_KIND_ORDER[ev.kind]))
        return events


class OpenF1LiveClient:
    """Checks real OpenF1 live session status and pulls incremental live race batches."""

    def __init__(
        self,
        *,
        auth: OpenF1AuthManager | None = None,
        transport: httpx.AsyncBaseTransport | None = None,
        status_ttl_s: float = 45.0,
    ) -> None:
        self._auth = auth or OpenF1AuthManager()
        self._transport = transport
        self._status_ttl_s = status_ttl_s
        self._cached_status: LiveStatusResponse | None = None
        self._cached_at_mono: float = 0.0

    def _make_client(self) -> httpx.AsyncClient:
        return httpx.AsyncClient(
            timeout=httpx.Timeout(6.0, connect=4.0),
            transport=self._transport,
        )

    async def get_live_status(
        self,
        *,
        now_utc: datetime | None = None,
        bypass_cache: bool = False,
    ) -> LiveStatusResponse:
        now_mono = time.monotonic()
        if (
            not bypass_cache
            and self._cached_status is not None
            and (now_mono - self._cached_at_mono) < self._status_ttl_s
        ):
            return self._cached_status

        now = now_utc or datetime.now(tz=UTC)
        checked_iso = now.isoformat()
        try:
            async with self._make_client() as client:
                headers = await self._auth.get_headers(client)
                latest_resp = await client.get(
                    f"{OPENF1_BASE_URL}/sessions",
                    params={"session_key": "latest"},
                    headers=headers,
                )
                if latest_resp.status_code in (401, 403):
                    res = LiveStatusResponse(
                        state="live_auth_required",
                        checked_at_utc=checked_iso,
                        openf1_authenticated=self._auth.is_configured,
                        message=(
                            "An FIA session is live right now. OpenF1 blocks unauthenticated "
                            "requests during live sessions. Set OPENF1_USERNAME and "
                            "OPENF1_PASSWORD on the server for live telemetry, or use the "
                            "live wall-clock race simulator."
                        ),
                    )
                    self._cached_status = res
                    self._cached_at_mono = now_mono
                    return res

                if latest_resp.status_code != 200:
                    raise httpx.HTTPStatusError(
                        f"OpenF1 returned HTTP {latest_resp.status_code}",
                        request=latest_resp.request,
                        response=latest_resp,
                    )

                latest_rows = validate_sessions_json(latest_resp.content)
                latest_info = _to_session_info(latest_rows[-1]) if latest_rows else None
                if latest_rows:
                    raw_latest = latest_rows[-1]
                    start_dt = raw_latest.date_start
                    end_dt = raw_latest.date_end
                    if start_dt is not None:
                        start_utc = (
                            start_dt.astimezone(UTC)
                            if start_dt.tzinfo
                            else start_dt.replace(tzinfo=UTC)
                        )
                        end_utc = (
                            (
                                end_dt.astimezone(UTC)
                                if end_dt.tzinfo
                                else end_dt.replace(tzinfo=UTC)
                            )
                            if end_dt is not None
                            else start_utc + timedelta(hours=2, minutes=30)
                        )
                        if (
                            start_utc - timedelta(minutes=15)
                            <= now
                            <= end_utc + timedelta(minutes=15)
                        ):
                            res = LiveStatusResponse(
                                state="live_active",
                                checked_at_utc=checked_iso,
                                openf1_authenticated=self._auth.is_configured,
                                message=(
                                    f"Live session active: {latest_info.year} "
                                    f"{latest_info.circuit} {latest_info.session_name}."
                                    if latest_info
                                    else "Live FIA session active."
                                ),
                                active_session=latest_info,
                                latest_completed_session=None,
                            )
                            self._cached_status = res
                            self._cached_at_mono = now_mono
                            return res

                # Session is idle: check season schedule for the next upcoming session.
                next_info: LiveSessionInfo | None = None
                sched_resp = await client.get(
                    f"{OPENF1_BASE_URL}/sessions",
                    params={"year": str(now.year)},
                    headers=headers,
                )
                if sched_resp.status_code == 200:
                    season_rows = validate_sessions_json(sched_resp.content)
                    upcoming: list[tuple[datetime, RawSessionPayload]] = []
                    for s in season_rows:
                        if s.date_start is None:
                            continue
                        dt = (
                            s.date_start.astimezone(UTC)
                            if s.date_start.tzinfo
                            else s.date_start.replace(tzinfo=UTC)
                        )
                        if dt > now:
                            upcoming.append((dt, s))
                    if upcoming:
                        upcoming.sort(key=lambda pair: pair[0])
                        next_info = _to_session_info(upcoming[0][1])

                msg = (
                    f"No live FIA session on track. Next session: {next_info.circuit} "
                    f"{next_info.session_name} ({next_info.date_start[:16]} UTC)."
                    if next_info
                    else "No live FIA session on track. Running in live wall-clock simulation mode."
                )
                res = LiveStatusResponse(
                    state="idle",
                    checked_at_utc=checked_iso,
                    openf1_authenticated=self._auth.is_configured,
                    message=msg,
                    active_session=None,
                    next_session=next_info,
                    latest_completed_session=latest_info,
                )
                self._cached_status = res
                self._cached_at_mono = now_mono
                return res
        except (httpx.HTTPError, ValueError):
            res = LiveStatusResponse(
                state="offline",
                checked_at_utc=checked_iso,
                openf1_authenticated=self._auth.is_configured,
                message=(
                    "OpenF1 live feed is unreachable right now. Use the live wall-clock "
                    "race simulator or replay audit mode."
                ),
            )
            self._cached_status = res
            self._cached_at_mono = now_mono
            return res

    async def fetch_session_batch(
        self,
        session_key: int,
        *,
        min_lap: int = 1,
    ) -> tuple[
        list[RawDriverPayload],
        list[RawStintPayload],
        list[RawLapPayload],
        list[RawPitPayload],
        list[RawRaceControlPayload],
        list[RawWeatherPayload],
    ]:
        async with self._make_client() as client:
            headers = await self._auth.get_headers(client)

            async def _get(ep: str, params: dict[str, str]) -> bytes | None:
                resp = await client.get(f"{OPENF1_BASE_URL}/{ep}", params=params, headers=headers)
                if resp.status_code == 404:
                    return None
                resp.raise_for_status()
                return resp.content

            sk = str(session_key)
            drv_b = await _get("drivers", {"session_key": sk})
            stint_b = await _get("stints", {"session_key": sk})
            lap_b = await _get("laps", {"session_key": sk, "lap_number>=": str(max(1, min_lap))})
            pit_b = await _get("pit", {"session_key": sk})
            rc_b = await _get("race_control", {"session_key": sk})
            w_b = await _get("weather", {"session_key": sk})

            return (
                validate_drivers_json(drv_b) if drv_b is not None else [],
                validate_stints_json(stint_b) if stint_b is not None else [],
                validate_laps_json(lap_b) if lap_b is not None else [],
                validate_pits_json(pit_b) if pit_b is not None else [],
                validate_race_control_json(rc_b) if rc_b is not None else [],
                validate_weather_json(w_b) if w_b is not None else [],
            )
