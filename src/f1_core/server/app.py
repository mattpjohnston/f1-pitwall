"""Litestar + Granian HTTP and WebSocket causal replay server wrapping StrategyEngine."""

from __future__ import annotations

import asyncio
import json
import mimetypes
import os
import time
from pathlib import Path
from typing import Literal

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
from f1_core.ingest.openf1_live import (
    IncrementalRaceNormalizer,
    LiveStatusResponse,
    OpenF1LiveClient,
)
from f1_core.ingest.qualifying import (
    QualiSessionMeta,
    discover_qualifying_sessions,
    load_qualifying_session,
)
from f1_core.models.live_registry import LiveMLModels, load_live_models
from f1_core.models.pace_bayes import PriorParams, fit_priors
from f1_core.models.pit_policy import DryCompound
from f1_core.models.practice import PracticeIntelligenceBundle, build_practice_bundle
from f1_core.models.qualifying import QualifyingIntelligenceBundle, build_qualifying_intelligence
from f1_core.models.sc_timing import SafetyCarForecast
from f1_core.server.copilot import (
    CopilotQueryRequest,
    CopilotResponse,
    run_pitwall_copilot,
)
from f1_core.sim.grid import (
    LiveRaceFieldForecast,
    NashPitDuelResult,
    PitWindowRegretCurve,
    SimInitialGrid,
    SimPerturbation,
)
from f1_core.sim.prerace import PreRaceSimulationBundle, simulate_prerace_full_gp
from f1_core.sim.rust_accel import (
    forecast_live_field_rust,
    solve_nash_pit_duel_rust,
    sweep_pit_window_rust,
)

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
    """Request payload to run the coupled 20-car Nash/Stackelberg pit duel."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    grid: SimInitialGrid
    ego_driver_number: int = Field(ge=1, le=99)
    rival_driver_number: int = Field(ge=1, le=99)
    candidate_pit_laps: list[int | None] = Field(min_length=1)
    next_compound: DryCompound = "HARD"
    n_rollouts: int = Field(default=200, ge=20, le=1000)
    seed: int = Field(default=42, ge=0)


class LiveScenarioRequest(BaseModel):
    """Request payload for instant pit-wall incident counterfactuals."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    trigger: Literal["baseline", "sc_now", "rival_boxes_now", "slow_stop", "deg_spike"]
    grid: SimInitialGrid
    ego_driver_number: int = Field(ge=1, le=99)
    rival_driver_number: int | None = Field(default=None, ge=1, le=99)
    next_compound: DryCompound = "HARD"
    n_rollouts: int = Field(default=200, ge=40, le=600)
    seed: int = Field(default=42, ge=0)


class LiveFieldForecastRequest(BaseModel):
    """Request payload for real-time mid-race full 20-car Grand Prix finish simulation."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    grid: SimInitialGrid
    sc_hazard_multiplier: float = Field(default=1.0, ge=0.0, le=5.0)
    n_rollouts: int = Field(default=400, ge=40, le=1000)
    seed: int = Field(default=42, ge=0)


class PreRaceSimulateRequest(BaseModel):
    """Request payload to re-run a pre-race full Grand Prix simulation from FP2 + Qualifying."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    slug: str = Field(min_length=1)
    start_compound: DryCompound = "MEDIUM"
    rainfall: int = Field(default=0, ge=0, le=1)
    n_rollouts: int = Field(default=300, ge=80, le=800)
    seed: int = Field(default=42, ge=0)


class LiveScenarioResponse(BaseModel):
    """Structured pit-wall call returned by an incident trigger."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    trigger: str
    decision_lap: int
    call_stamp: str
    rationale: str
    expected_points_delta: float
    runtime_ms: float
    regret_curve: PitWindowRegretCurve | None = None
    nash_duel: NashPitDuelResult | None = None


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


def create_app(
    data_dir: Path | None = None,
    web_dir: Path | None = None,
    *,
    live_client: OpenF1LiveClient | None = None,
) -> Litestar:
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
    practice_cache: dict[str, PracticeIntelligenceBundle] = {}
    prerace_cache: dict[str, PreRaceSimulationBundle] = {}

    live_models_cache: LiveMLModels | None = None

    def _get_specs() -> list[RaceSpec]:
        return discover_cached_races(resolved_data_dir, require_pits=False)

    def _get_live_models() -> LiveMLModels:
        nonlocal live_models_cache
        if live_models_cache is not None:
            return live_models_cache
        specs = _get_specs()
        train_specs = [s for s in specs if s.split == "train_2024"][:8]
        fallback_priors = (
            fit_priors([load_race(s, resolved_data_dir) for s in train_specs])
            if train_specs
            else _default_priors()
        )
        live_models_cache = load_live_models(
            bundles_dir=resolved_bundles_dir,
            fallback_priors=fallback_priors,
        )
        return live_models_cache

    def _make_engine() -> StrategyEngine:
        models = _get_live_models()
        return StrategyEngine(
            models.priors,
            hybrid_bundle=models.hybrid_bundle,
            pit_policy=models.pit_policy,
            sc_timing=models.sc_timing,
            ml7_bundle=models.ml7_bundle,
            neural_hawkes=models.neural_hawkes,
        )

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
        engine = _make_engine()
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
        engine = _make_engine()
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

    @get("/api/practice/{slug:str}", sync_to_thread=False)
    def get_practice_intelligence(slug: FromPath[str]) -> PracticeIntelligenceBundle:
        if slug in practice_cache:
            return practice_cache[slug]
        try:
            bundle = build_practice_bundle(slug, data_dir=resolved_data_dir)
        except FileNotFoundError as err:
            raise HTTPException(status_code=404, detail=str(err)) from err
        practice_cache[slug] = bundle
        return bundle

    @get("/api/prerace/{slug:str}", sync_to_thread=False)
    def get_prerace_simulation(slug: FromPath[str]) -> PreRaceSimulationBundle:
        if slug in prerace_cache:
            return prerace_cache[slug]
        cached_file = resolved_bundles_dir / f"prerace_{slug}.json"
        if cached_file.is_file():
            bundle = PreRaceSimulationBundle.model_validate_json(
                cached_file.read_text(encoding="utf-8")
            )
            prerace_cache[slug] = bundle
            return bundle
        raise HTTPException(status_code=404, detail=f"No pre-race bundle for {slug}")

    @post("/api/prerace/simulate", status_code=200, sync_to_thread=False)
    def post_prerace_simulate(data: JSONBody[PreRaceSimulateRequest]) -> PreRaceSimulationBundle:
        models = _get_live_models()
        if models.sc_timing is None:
            raise HTTPException(status_code=503, detail="Safety Car timing model not loaded")
        try:
            practice = build_practice_bundle(data.slug, data_dir=resolved_data_dir)
        except FileNotFoundError as err:
            raise HTTPException(status_code=404, detail=str(err)) from err
        case_path = resolved_bundles_dir / f"case_{data.slug}.json"
        if not case_path.is_file():
            raise HTTPException(status_code=404, detail=f"Missing circuit priors for {data.slug}")
        case_raw = json.loads(case_path.read_text(encoding="utf-8"))
        circuit_priors = SimInitialGrid.model_validate(case_raw["sim_grid"])
        quali_path = resolved_bundles_dir / f"quali_{data.slug}.json"
        qualifying = (
            QualifyingIntelligenceBundle.model_validate_json(quali_path.read_text(encoding="utf-8"))
            if quali_path.is_file()
            else None
        )
        return simulate_prerace_full_gp(
            practice=practice,
            qualifying=qualifying,
            circuit_priors=circuit_priors,
            sc_timing=models.sc_timing,
            start_compound=data.start_compound,
            rainfall=data.rainfall,
            n_rollouts=data.n_rollouts,
            seed=data.seed,
            neural_hawkes=models.neural_hawkes,
            prerace_set_v4=models.set_transformer_v4_pre,
        )

    @get("/api/sc-forecast", sync_to_thread=False)
    def get_sc_forecast(
        circuit: FromQuery[str] = "Sakhir",
        current_lap: FromQuery[int] = 0,
        total_laps: FromQuery[int] = 57,
        rainfall: FromQuery[int] = 0,
        prev_sc_count: FromQuery[int] = 0,
        laps_since_last_sc: FromQuery[int | None] = None,
    ) -> SafetyCarForecast:
        models = _get_live_models()
        if models.sc_timing is None:
            raise HTTPException(status_code=503, detail="Safety Car timing model not loaded")
        return models.sc_timing.forecast(
            circuit=circuit,
            current_lap=max(0, current_lap),
            total_laps=max(1, total_laps),
            rainfall=1 if rainfall > 0 else 0,
            prev_sc_count=max(0, prev_sc_count),
            laps_since_last_sc=laps_since_last_sc,
            neural_hawkes=models.neural_hawkes,
        )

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

    openf1_live = live_client or OpenF1LiveClient()

    @get("/api/live/status")
    async def get_live_status() -> LiveStatusResponse:
        return await openf1_live.get_live_status()

    @post("/api/live/scenario", status_code=200, sync_to_thread=False)
    def post_live_scenario(data: JSONBody[LiveScenarioRequest]) -> LiveScenarioResponse:
        t0 = time.perf_counter()
        grid = data.grid
        d_lap = grid.decision_lap
        cands: list[int | None] = [
            lap
            for lap in (d_lap + 1, d_lap + 2, d_lap + 4, d_lap + 6)
            if lap <= grid.total_laps - 2
        ]
        if not cands:
            cands = [None]
        else:
            cands.append(None)

        if data.trigger == "rival_boxes_now":
            rival_dn = data.rival_driver_number
            if rival_dn is None:
                sorted_cars = sorted(grid.cars, key=lambda c: c.cum_time_s)
                rival_dn = next(
                    (
                        c.driver_number
                        for c in sorted_cars
                        if c.driver_number != data.ego_driver_number
                    ),
                    data.ego_driver_number,
                )
            duel_cands: list[int | None] = []
            for cand in cands:
                if cand is not None and len(duel_cands) < 4:
                    duel_cands.append(cand)
            if not duel_cands:
                duel_cands.append(min(grid.total_laps - 1, d_lap + 1))
            duel = solve_nash_pit_duel_rust(
                grid,
                data.ego_driver_number,
                rival_dn,
                duel_cands,
                next_compound=data.next_compound,
                n_rollouts=data.n_rollouts,
                seed=data.seed,
            )
            dt_ms = (time.perf_counter() - t0) * 1000.0
            cover_now = duel.stackelberg_ego_lap == d_lap + 1
            call = (
                f"COVER {duel.rival_driver_code} THIS LAP"
                if cover_now
                else f"OVERCUT TO LAP {duel.stackelberg_ego_lap}"
            )
            return LiveScenarioResponse(
                trigger=data.trigger,
                decision_lap=d_lap,
                call_stamp=call,
                rationale=(
                    f"If {duel.rival_driver_code} pits now, pitting on Lap "
                    f"{duel.stackelberg_ego_lap} for {data.next_compound} holds a "
                    f"{duel.stackelberg_prob_ego_ahead * 100.0:.0f}% chance of finishing ahead."
                ),
                expected_points_delta=round(
                    duel.stackelberg_ego_points - duel.nash_ego_expected_points, 2
                ),
                runtime_ms=round(dt_ms, 2),
                nash_duel=duel,
            )

        mutated = grid
        if data.trigger == "sc_now":
            mutated = grid.model_copy(update={"is_neutralized_now": True})
        elif data.trigger == "slow_stop":
            mutated = grid.model_copy(update={"pit_lane_loss_s": grid.pit_lane_loss_s + 2.0})
        elif data.trigger == "deg_spike":
            mutated = grid.model_copy(
                update={
                    "cars": [
                        c.model_copy(update={"beta_mean": c.beta_mean * 1.25}) for c in grid.cars
                    ]
                }
            )

        curve = sweep_pit_window_rust(
            mutated,
            data.ego_driver_number,
            cands,
            next_compound=data.next_compound,
            n_rollouts=data.n_rollouts,
            seed=data.seed,
            include_sensitivity=False,
        )
        dt_ms = (time.perf_counter() - t0) * 1000.0
        stay_opt = next(
            (o for o in curve.options if o.candidate_pit_lap is None), curve.options[-1]
        )
        delta_pts = round(curve.best_expected_points - stay_opt.expected_points, 2)
        if curve.best_pit_lap is None:
            call_stamp = "STAY OUT"
            rationale = (
                f"Staying out scores {curve.best_expected_points:.2f} expected points from "
                f"Lap {d_lap}."
            )
        elif curve.best_pit_lap <= d_lap + 1:
            call_stamp = (
                f"BOX UNDER SAFETY CAR · {data.next_compound}"
                if data.trigger == "sc_now"
                else f"BOX THIS LAP · {data.next_compound}"
            )
            rationale = (
                f"Boxing on Lap {curve.best_pit_lap} gains {delta_pts:+.2f} expected points "
                f"against staying out."
            )
        else:
            call_stamp = f"STAY OUT · BOX LAP {curve.best_pit_lap}"
            rationale = (
                f"Waiting until Lap {curve.best_pit_lap} for {data.next_compound} scores "
                f"{curve.best_expected_points:.2f} expected points."
            )
        return LiveScenarioResponse(
            trigger=data.trigger,
            decision_lap=d_lap,
            call_stamp=call_stamp,
            rationale=rationale,
            expected_points_delta=delta_pts,
            runtime_ms=round(dt_ms, 2),
            regret_curve=curve,
        )

    @post("/api/live/forecast", status_code=200, sync_to_thread=False)
    def post_live_field_forecast(
        data: JSONBody[LiveFieldForecastRequest],
    ) -> LiveRaceFieldForecast:
        """Simulate the remaining laps for all 20 cars using fused ML models and SC-HAWKES."""
        sim_models_path = resolved_bundles_dir / "sim_models.json"
        models_json = (
            sim_models_path.read_text(encoding="utf-8") if sim_models_path.is_file() else None
        )
        pert = SimPerturbation(sc_hazard_multiplier=data.sc_hazard_multiplier)
        fc = forecast_live_field_rust(
            data.grid,
            models_json_override=models_json,
            n_rollouts=data.n_rollouts,
            seed=data.seed,
            perturbation=pert,
        )
        live_models = _get_live_models()
        if live_models.set_transformer_v4_mid is not None:
            fc = live_models.set_transformer_v4_mid.refine_forecast(data.grid, fc)
        elif live_models.set_transformer is not None:
            fc = live_models.set_transformer.refine_forecast(data.grid, fc, blend_weight=0.5)
        return fc

    @websocket("/ws/live/openf1")
    async def ws_live_openf1(socket: WebSocket[object, object, State]) -> None:
        """Stream real live OpenF1 race snapshots when an FIA session is active."""
        await socket.accept()
        status = await openf1_live.get_live_status(bypass_cache=True)
        await socket.send_text(
            json.dumps({"kind": "status", "status": status.model_dump(mode="json")})
        )
        if status.state != "live_active" or status.active_session is None:
            await socket.close(code=1000)
            return

        sess = status.active_session
        normalizer = IncrementalRaceNormalizer(
            session_key=sess.session_key, year=sess.year, circuit=sess.circuit
        )
        engine = _make_engine()
        engine.reset(sess.session_key, sess.year, sess.circuit, sess.scheduled_laps)
        try:
            while True:
                drvs, stints, laps, pits, rc, weather = await openf1_live.fetch_session_batch(
                    sess.session_key,
                    min_lap=max(1, normalizer.max_lap - 1),
                )
                normalizer.ingest_drivers(drvs)
                normalizer.ingest_stints(stints)
                events = normalizer.ingest_batch(
                    laps=laps, pits=pits, race_control=rc, weather=weather
                )
                for ev in events:
                    engine.observe(ev)
                if events:
                    await socket.send_text(
                        json.dumps(
                            {
                                "kind": "snapshot",
                                "snapshot": engine.snapshot().model_dump(mode="json"),
                            }
                        )
                    )
                else:
                    await socket.send_text(json.dumps({"kind": "heartbeat"}))
                await asyncio.sleep(float(status.poll_interval_s))
        except WebSocketDisconnect:
            return

    @websocket("/ws/live/{session_key:int}")
    async def ws_live_stream(
        socket: WebSocket[object, object, State],
        session_key: FromPath[int],
        start_lap: FromQuery[int] = 1,
        max_laps: FromQuery[int] = 100,
        delay_ms: FromQuery[int] = 250,
    ) -> None:
        """Cached-session pit-wall WebSocket emitting strictly causal lap snapshots."""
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
        if clean_rel.startswith(("api/", "ws/")):
            raise HTTPException(status_code=404, detail="Endpoint not found")
        candidate = (resolved_web_dir / clean_rel).resolve()
        if candidate.is_relative_to(resolved_web_dir) and candidate.is_file():
            guessed = _MIME_OVERRIDES.get(
                candidate.suffix.lower(),
                mimetypes.guess_type(str(candidate))[0] or "application/octet-stream",
            )
            return File(path=candidate, content_disposition_type="inline", media_type=guessed)
        if "." not in Path(clean_rel).name:
            return _serve_index_html()
        raise HTTPException(status_code=404, detail="Asset not found")

    return Litestar(
        route_handlers=[
            get_health,
            get_races,
            get_replay_at_lap,
            get_qualifying_sessions,
            get_qualifying_intelligence,
            get_practice_intelligence,
            get_prerace_simulation,
            post_prerace_simulate,
            get_sc_forecast,
            post_nash_duel,
            post_copilot_query,
            get_live_status,
            post_live_scenario,
            post_live_field_forecast,
            ws_replay_session,
            ws_live_openf1,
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
