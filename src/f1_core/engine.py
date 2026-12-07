"""Unified strictly causal StrategyEngine emitting validated RaceSnapshot frames.

Consumes `RaceEvent` items in chronological order (from historical archives, replay
clocks, or a future live OpenF1 MQTT/WebSocket adapter) and produces versioned,
Pydantic-validated `RaceSnapshot` state frames on demand.
"""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass
from typing import assert_never

import numpy as np
from threadpoolctl import threadpool_limits

from f1_core.core.events import LapEvent, PitEvent, RaceControlEvent, RaceEvent, WeatherEvent
from f1_core.core.penalties import CausalPenaltyTracker
from f1_core.core.snapshot import (
    SNAPSHOT_SCHEMA_VERSION,
    CarSnapshot,
    RaceSnapshot,
    TrackStatus,
    classify_track_status_event,
    compute_pit_corrected_positions,
)
from f1_core.core.types import LapRecord
from f1_core.models.pace_bayes import PriorParams
from f1_core.models.pace_hybrid import (
    CausalFeatureStream,
    HybridPaceBundle,
    OnlineACI,
    compute_hybrid_scale,
)


@dataclass
class _CarLiveState:
    last_lap: LapRecord
    stops_completed: int = 0
    pred_h1: float | None = None
    pred_h5: float | None = None
    pred_h5_hw80: float | None = None


class StrategyEngine:
    """I/O-agnostic event-driven F1 strategy core (`RaceEvent -> RaceSnapshot`)."""

    def __init__(
        self,
        priors: PriorParams,
        hybrid_bundle: HybridPaceBundle | None = None,
    ) -> None:
        self.priors = priors
        self.hybrid_bundle = hybrid_bundle
        self.stream = CausalFeatureStream(priors, pooling_mode="team_adaptive")
        self.penalties = CausalPenaltyTracker()
        self._aci_h5 = OnlineACI(alpha=0.20, step_size=0.04, horizon=5)

        self._session_key = 0
        self._year = 2025
        self._circuit = ""
        self._total_laps = 55
        self._as_of_ts = 0.0
        self._track_status: TrackStatus = "GREEN"
        self._track_temp = 30.0
        self._rainfall = 0
        self._cars: dict[int, _CarLiveState] = {}
        self._recent_clean_laps: deque[float] = deque(maxlen=40)

    def reset(
        self,
        session_key: int,
        year: int,
        circuit: str,
        total_laps: int,
    ) -> None:
        self._session_key = session_key
        self._year = year
        self._circuit = circuit
        self._total_laps = max(total_laps, 1)
        self._as_of_ts = 0.0
        self._track_status = "GREEN"
        self._track_temp = 30.0
        self._rainfall = 0
        self._cars = {}
        self._recent_clean_laps.clear()
        self.stream.reset(circuit, self._total_laps)
        self.penalties.reset()
        self._aci_h5 = OnlineACI(alpha=0.20, step_size=0.04, horizon=5)

    def observe(self, event: RaceEvent) -> None:
        self._as_of_ts = max(self._as_of_ts, event.event_ts)
        self.penalties.observe(event)

        if isinstance(event, WeatherEvent):
            self._track_temp = event.track_temp
            self._rainfall = event.rainfall
        elif isinstance(event, RaceControlEvent):
            next_status = classify_track_status_event(event.message, event.flag, self._track_status)
            if next_status is not None:
                self._track_status = next_status
        elif isinstance(event, PitEvent):
            car = self._cars.get(event.pit.driver_number)
            if car is not None:
                car.stops_completed += 1
        elif isinstance(event, LapEvent):
            self._handle_lap(event.lap)
        else:
            assert_never(event)

    def _handle_lap(self, lp: LapRecord) -> None:
        self._aci_h5.resolve_if_present(lp)
        self.stream.observe(lp)
        self._track_temp = lp.track_temp
        self._rainfall = lp.rainfall
        if lp.is_clean:
            self._recent_clean_laps.append(lp.lap_duration)

        prev = self._cars.get(lp.driver_number)
        stops = prev.stops_completed if prev is not None else max(0, lp.stint_number - 1)
        # Ensure stops count stays synchronized with observed stint_number transitions
        stops = max(stops, lp.stint_number - 1)

        pred_h1: float | None = None
        pred_h5: float | None = None
        pred_h5_hw80: float | None = None

        b1 = self.stream.build_features(lp, 1)
        b5 = self.stream.build_features(lp, 5)
        if b1 is not None or b5 is not None:
            # Single-row HGBDT calls pay ~7ms OpenMP barrier spin-up unless limited to 1 thread.
            with threadpool_limits(limits=1, user_api="openmp"):
                if b1 is not None:
                    vec1, m1_mean1, _ = b1
                    r1 = (
                        float(self.hybrid_bundle.models[1].predict(vec1.reshape(1, -1))[0])
                        if self.hybrid_bundle is not None and 1 in self.hybrid_bundle.models
                        else 0.0
                    )
                    pred_h1 = m1_mean1 + r1

                if b5 is not None:
                    vec5, m1_mean5, m1_std5 = b5
                    r5 = (
                        float(self.hybrid_bundle.models[5].predict(vec5.reshape(1, -1))[0])
                        if self.hybrid_bundle is not None and 5 in self.hybrid_bundle.models
                        else 0.0
                    )
                    pred_h5 = m1_mean5 + r5
                    if lp.is_clean:
                        hyb_scale5 = compute_hybrid_scale(m1_std5, self.hybrid_bundle, 5)
                        pred_h5_hw80 = self._aci_h5.register(
                            lp.driver_number,
                            lp.lap_number + 5,
                            pred_h5,
                            hyb_scale5,
                            stint_number=lp.stint_number,
                        )

        self._cars[lp.driver_number] = _CarLiveState(
            last_lap=lp,
            stops_completed=stops,
            pred_h1=pred_h1,
            pred_h5=pred_h5,
            pred_h5_hw80=pred_h5_hw80,
        )

    def snapshot(self) -> RaceSnapshot:
        """Emit a strictly validated Pydantic RaceSnapshot as of the latest observed event."""
        if not self._cars:
            return RaceSnapshot(
                schema_version=SNAPSHOT_SCHEMA_VERSION,
                session_key=self._session_key,
                year=self._year,
                circuit=self._circuit or "Unknown",
                as_of_ts=self._as_of_ts,
                leader_lap=0,
                total_laps=self._total_laps,
                track_status=self._track_status,
                track_temp=self._track_temp,
                rainfall=self._rainfall,
                cars=[],
            )

        pit_loss_est = self.priors.pit_lane_median_by_circuit.get(
            self._circuit, self.priors.pit_lane_global_median
        ) + max(self.priors.out_lap_penalty_s, 0.0)

        # Rank cars live by (-lap_number, finish_ts)
        ordered = sorted(
            self._cars.values(),
            key=lambda c: (-c.last_lap.lap_number, c.last_lap.finish_ts),
        )
        leader = ordered[0].last_lap
        leader_lap = leader.lap_number
        ref_lap_s = (
            float(np.median(list(self._recent_clean_laps)))
            if self._recent_clean_laps
            else float(np.clip(leader.lap_duration, 60.0, 140.0))
        )

        pit_corr_input = [
            (
                c.last_lap.driver_number,
                c.last_lap.lap_number,
                c.last_lap.finish_ts,
                c.stops_completed,
                self.penalties.unserved_seconds(c.last_lap.driver_number),
            )
            for c in ordered
        ]
        pit_corr_ranks = compute_pit_corrected_positions(
            pit_corr_input, pit_loss_s=pit_loss_est, ref_lap_s=ref_lap_s
        )

        car_snaps: list[CarSnapshot] = []
        for live_pos, c in enumerate(ordered, start=1):
            lp = c.last_lap
            post = self.stream.m1.posterior(lp.driver_number)
            deg_m = float(post[0][1]) if post is not None else None
            deg_s = float(max(float(post[1][1, 1]), 0.0) ** 0.5) if post is not None else None
            gap_leader = max(
                0.0,
                lp.finish_ts + float(leader_lap - lp.lap_number) * ref_lap_s - leader.finish_ts,
            )
            car_snaps.append(
                CarSnapshot(
                    driver_number=lp.driver_number,
                    driver_code=lp.driver_code,
                    team_name=lp.team_name,
                    lap_number=lp.lap_number,
                    live_position=live_pos,
                    pit_corrected_position=pit_corr_ranks[lp.driver_number],
                    stops_completed=c.stops_completed,
                    compound=lp.compound,
                    tyre_age=lp.tyre_age,
                    gap_to_leader_s=gap_leader,
                    gap_ahead_s=lp.gap_ahead_finish,
                    unserved_penalty_s=self.penalties.unserved_seconds(lp.driver_number),
                    deg_slope_mean=deg_m,
                    deg_slope_std=deg_s,
                    pred_lap_h1_s=c.pred_h1,
                    pred_lap_h5_s=c.pred_h5,
                    pred_lap_h5_hw80_s=c.pred_h5_hw80,
                )
            )

        return RaceSnapshot(
            schema_version=SNAPSHOT_SCHEMA_VERSION,
            session_key=self._session_key,
            year=self._year,
            circuit=self._circuit,
            as_of_ts=self._as_of_ts,
            leader_lap=leader_lap,
            total_laps=self._total_laps,
            track_status=self._track_status,
            track_temp=self._track_temp,
            rainfall=self._rainfall,
            cars=car_snaps,
        )
