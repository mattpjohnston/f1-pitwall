"""Litestar + Granian HTTP and WebSocket causal replay server wrapping StrategyEngine."""

from __future__ import annotations

import asyncio
import mimetypes
import os
from pathlib import Path

from litestar import Litestar, MediaType, WebSocket, get, post, websocket
from litestar.config.cors import CORSConfig
from litestar.datastructures import State
from litestar.exceptions import HTTPException, WebSocketDisconnect
from litestar.params import FromPath, FromQuery, JSONBody
from litestar.response import File, Response
from pydantic import BaseModel, ConfigDict, Field

from f1_core.core.events import LapEvent
from f1_core.core.snapshot import SNAPSHOT_SCHEMA_VERSION, RaceSnapshot
from f1_core.core.types import RaceSpec
from f1_core.engine import StrategyEngine
from f1_core.ingest.loader import build_event_stream, load_race
from f1_core.ingest.manifest import discover_cached_races
from f1_core.ingest.qualifying import (
    QualiSessionMeta,
    discover_qualifying_sessions,
    load_qualifying_session,
)
from f1_core.models.pace_bayes import PriorParams, fit_priors
from f1_core.models.pit_policy import DryCompound
from f1_core.models.qualifying import QualifyingIntelligenceBundle, build_qualifying_intelligence
from f1_core.server.copilot import (
    CopilotQueryRequest,
    CopilotResponse,
    run_pitwall_copilot,
)
from f1_core.sim.grid import NashPitDuelResult, SimInitialGrid
from f1_core.sim.rust_accel import solve_nash_pit_duel_rust

DEFAULT_DATA_DIR = Path(__file__).resolve().parents[3] / "data"
DEFAULT_WEB_DIR = Path(__file__).resolve().parents[3] / "web"
_LIVE_META_TAG = '<meta name="f1-pitwall-live-server" content="true" />'

_MIME_OVERRIDES: dict[str, str] = {
    ".css": "text/css",
    ".html": "text/html",
    ".js": "text/javascript",
    ".json": "application/json",
    ".mjs": "text/javascript",
    ".svg": "image/svg+xml",
    ".wasm": "application/wasm",
}


class HealthResponse(BaseModel):
    """Server readiness and cached race count summary."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    status: str = Field(min_length=1)
    cached_races: int = Field(ge=0)
    schema_version: str = Field(min_length=1)


class CachedRaceSummary(BaseModel):
    """Public summary row for one cached Grand Prix session."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    session_key: int = Field(ge=1)
    year: int = Field(ge=2018, le=2035)
    circuit: str = Field(min_length=1)
    date: str = Field(min_length=1)
    split: str = Field(min_length=1)


class NashDuelRequest(BaseModel):
    """Request payload to run the Rust coupled 20-car Nash/Stackelberg pit duel."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    grid: SimInitialGrid
    ego_driver_number: int = Field(ge=1, le=99)
    rival_driver_number: int = Field(ge=1, le=99)
    candidate_pit_laps: list[int | None] = Field(min_length=1)
    next_compound: DryCompound = "HARD"
    n_rollouts: int = Field(default=200, ge=20, le=1000)
    seed: int = Field(default=42, ge=0)


def _default_priors() -> PriorParams:
    """Fallback physical priors used when no 2024 training cache is present on disk."""
    return PriorParams(
        fuel_burn_s_per_lap=0.06,
        dirty_air_amp_s=0.45,
        dirty_air_tau_s=1.6,
        dirty_air_decay_rho=0.80,
        track_temp_coef=0.01,
        obs_var=0.09,
        traffic_obs_var_extra=0.12,
        drift_var_per_lap=0.02,
        between_car_slope_var=0.001,
        forgetting_lambda=0.95,
        global_compound_slope_mean={"SOFT": 0.11, "MEDIUM": 0.07, "HARD": 0.04},
        global_compound_slope_var={"SOFT": 0.002, "MEDIUM": 0.0015, "HARD": 0.001},
        circuit_compound_slope_mean={},
        circuit_compound_slope_var={},
        compound_pace_offset_vs_medium={"SOFT": -0.35, "MEDIUM": 0.0, "HARD": 0.35},
        b0_horizon_std={1: 0.6, 3: 0.8, 5: 1.0, 10: 1.4},
        b1_horizon_std={1: 0.55, 3: 0.75, 5: 0.95, 10: 1.3},
        pit_lane_median_by_circuit={},
        pit_lane_global_median=22.0,
        pit_stop_std=0.6,
        out_lap_penalty_s=1.8,
        out_lap_penalty_std=0.6,
        sc_hazard_per_lap=0.015,
        vsc_hazard_per_lap=0.015,
    )


def _inject_live_server_meta(html: str) -> str:
    if 'name="f1-pitwall-live-server"' in html:
        return html
    if "</head>" in html:
        return html.replace("</head>", f"  {_LIVE_META_TAG}\n</head>", 1)
    return f"{_LIVE_META_TAG}\n{html}"


def _resolve_default_web_dir() -> Path:
    built = DEFAULT_WEB_DIR / "dist" / "client"
    return built if (built / "index.html").is_file() else DEFAULT_WEB_DIR


def create_app(data_dir: Path | None = None, web_dir: Path | None = None) -> Litestar:
    """Construct a Litestar HTTP + WebSocket app serving causal StrategyEngine snapshots."""
    resolved_data_dir = (data_dir if data_dir is not None else DEFAULT_DATA_DIR).resolve()
    resolved_web_dir = (web_dir if web_dir is not None else _resolve_default_web_dir()).resolve()
    resolved_quali_dir = resolved_data_dir / "qualifying"
    resolved_bundles_dir = (
        resolved_web_dir / "bundles"
        if (resolved_web_dir / "bundles").is_dir()
        else DEFAULT_WEB_DIR / "public" / "bundles"
    )
    quali_cache: dict[str, QualifyingIntelligenceBundle] = {}

    priors_cache: PriorParams | None = None

    def _get_specs() -> list[RaceSpec]:
        return discover_cached_races(resolved_data_dir, require_pits=False)

    def _get_priors() -> PriorParams:
        nonlocal priors_cache
        if priors_cache is not None:
            return priors_cache
        specs = _get_specs()
        train_specs = [s for s in specs if s.split == "train_2024"][:8]
        if train_specs:
            train_races = [load_race(s, resolved_data_dir) for s in train_specs]
            priors_cache = fit_priors(train_races)
        else:
            priors_cache = _default_priors()
        return priors_cache

    def _find_spec(session_key: int) -> RaceSpec | None:
        return next((s for s in _get_specs() if s.session_key == session_key), None)

    @get("/api/health", sync_to_thread=False)
    def get_health() -> HealthResponse:
        specs = _get_specs()
        return HealthResponse(
            status="ok",
            cached_races=len(specs),
            schema_version=SNAPSHOT_SCHEMA_VERSION,
        )

    @get("/api/races", sync_to_thread=False)
    def get_races() -> list[CachedRaceSummary]:
        return [
            CachedRaceSummary(
                session_key=s.session_key,
                year=s.year,
                circuit=s.circuit,
                date=s.date,
                split=s.split,
            )
            for s in _get_specs()
        ]

    @get("/api/replay/{session_key:int}/lap/{lap_number:int}", sync_to_thread=False)
    def get_replay_at_lap(session_key: FromPath[int], lap_number: FromPath[int]) -> RaceSnapshot:
        if lap_number < 1:
            raise HTTPException(status_code=400, detail="lap_number must be >= 1")
        spec = _find_spec(session_key)
        if spec is None:
            raise HTTPException(
                status_code=404,
                detail=f"Session {session_key} not found in cached data directory",
            )
        race = load_race(spec, resolved_data_dir)
        stream = build_event_stream(race, resolved_data_dir)
        engine = StrategyEngine(_get_priors())
        engine.reset(spec.session_key, spec.year, spec.circuit, race.total_laps)
        for ev in stream:
            if isinstance(ev, LapEvent) and ev.lap.lap_number > lap_number:
                break
            engine.observe(ev)
        return engine.snapshot()

    async def _stream_session_snapshots(
        socket: WebSocket[object, object, State],
        session_key: int,
        start_lap: int,
        max_laps: int,
        delay_ms: int,
    ) -> None:
        clamped_start = max(start_lap, 1)
        clamped_max = max(1, min(max_laps, 100))
        clamped_delay = max(0, min(delay_ms, 1000))

        await socket.accept()
        spec = _find_spec(session_key)
        if spec is None:
            await socket.close(code=1008, reason=f"Session {session_key} not found")
            return

        race = load_race(spec, resolved_data_dir)
        stream = build_event_stream(race, resolved_data_dir)
        engine = StrategyEngine(_get_priors())
        engine.reset(spec.session_key, spec.year, spec.circuit, race.total_laps)

        current_lap = 0
        emitted = 0
        try:
            for ev in stream:
                if isinstance(ev, LapEvent) and ev.lap.lap_number > current_lap:
                    if current_lap >= clamped_start and current_lap > 0:
                        await socket.send_text(engine.snapshot().to_json_str())
                        emitted += 1
                        if emitted >= clamped_max:
                            break
                        if clamped_delay > 0:
                            await asyncio.sleep(clamped_delay / 1000.0)
                    current_lap = ev.lap.lap_number
                engine.observe(ev)

            if emitted < clamped_max and current_lap >= clamped_start and current_lap > 0:
                await socket.send_text(engine.snapshot().to_json_str())
            await socket.close(code=1000)
        except WebSocketDisconnect:
            return

    @websocket("/ws/replay/{session_key:int}")
    async def ws_replay_session(
        socket: WebSocket[object, object, State],
        session_key: FromPath[int],
        start_lap: FromQuery[int] = 1,
        max_laps: FromQuery[int] = 10,
        delay_ms: FromQuery[int] = 0,
    ) -> None:
        await _stream_session_snapshots(socket, session_key, start_lap, max_laps, delay_ms)

    @get("/api/qualifying", sync_to_thread=False)
    def get_qualifying_sessions() -> list[QualiSessionMeta]:
        return discover_qualifying_sessions(resolved_quali_dir)

    @get("/api/qualifying/{slug:str}", sync_to_thread=False)
    def get_qualifying_intelligence(slug: FromPath[str]) -> QualifyingIntelligenceBundle:
        if slug in quali_cache:
            return quali_cache[slug]
        try:
            sess = load_qualifying_session(slug, quali_dir=resolved_quali_dir)
        except FileNotFoundError as err:
            raise HTTPException(status_code=404, detail=str(err)) from err
        intel = build_qualifying_intelligence(sess)
        quali_cache[slug] = intel
        return intel

    @post("/api/strategy/nash-duel", status_code=200, sync_to_thread=False)
    def post_nash_duel(data: JSONBody[NashDuelRequest]) -> NashPitDuelResult:
        try:
            return solve_nash_pit_duel_rust(
                data.grid,
                data.ego_driver_number,
                data.rival_driver_number,
                data.candidate_pit_laps,
                next_compound=data.next_compound,
                n_rollouts=data.n_rollouts,
                seed=data.seed,
            )
        except ValueError as err:
            raise HTTPException(status_code=400, detail=str(err)) from err

    @post("/api/copilot/query", status_code=200, sync_to_thread=False)
    def post_copilot_query(data: JSONBody[CopilotQueryRequest]) -> CopilotResponse:
        return run_pitwall_copilot(
            data,
            bundles_dir=resolved_bundles_dir,
            quali_dir=resolved_quali_dir,
        )

    @websocket("/ws/live/{session_key:int}")
    async def ws_live_stream(
        socket: WebSocket[object, object, State],
        session_key: FromPath[int],
        start_lap: FromQuery[int] = 1,
        max_laps: FromQuery[int] = 15,
        delay_ms: FromQuery[int] = 250,
    ) -> None:
        """Live/Replay pit-wall WebSocket emitting strictly causal lap snapshots."""
        await _stream_session_snapshots(socket, session_key, start_lap, max_laps, delay_ms)

    def _serve_index_html() -> Response[str]:
        index_path = resolved_web_dir / "index.html"
        if not index_path.is_file():
            raise HTTPException(status_code=404, detail="Web UI index.html not found")
        raw_html = index_path.read_text(encoding="utf-8")
        return Response(content=_inject_live_server_meta(raw_html), media_type=MediaType.HTML)

    @get("/", sync_to_thread=False)
    def get_index_root() -> Response[str]:
        return _serve_index_html()

    @get("/index.html", sync_to_thread=False)
    def get_index_file() -> Response[str]:
        return _serve_index_html()

    @get("/{asset_path:path}", sync_to_thread=False)
    def get_static_asset(asset_path: FromPath[str]) -> File | Response[str]:
        clean_rel = asset_path.lstrip("/")
        if not clean_rel or clean_rel == "index.html":
            return _serve_index_html()
        candidate = (resolved_web_dir / clean_rel).resolve()
        if not candidate.is_relative_to(resolved_web_dir) or not candidate.is_file():
            raise HTTPException(status_code=404, detail="Asset not found")
        guessed = _MIME_OVERRIDES.get(
            candidate.suffix.lower(),
            mimetypes.guess_type(str(candidate))[0] or "application/octet-stream",
        )
        return File(path=candidate, content_disposition_type="inline", media_type=guessed)

    return Litestar(
        route_handlers=[
            get_health,
            get_races,
            get_replay_at_lap,
            get_qualifying_sessions,
            get_qualifying_intelligence,
            post_nash_duel,
            post_copilot_query,
            ws_replay_session,
            ws_live_stream,
            get_index_root,
            get_index_file,
            get_static_asset,
        ],
        cors_config=CORSConfig(allow_origins=["*"]),
    )


def create_default_app() -> Litestar:
    """ASGI factory entrypoint used by Granian worker processes."""
    data_env = os.environ.get("F1STRAT_DATA_DIR")
    web_env = os.environ.get("F1STRAT_WEB_DIR")
    data_dir = Path(data_env) if (data_env is not None and data_env != "") else None
    web_dir = Path(web_env) if (web_env is not None and web_env != "") else None
    return create_app(data_dir=data_dir, web_dir=web_dir)
