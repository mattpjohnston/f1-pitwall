"""Unified strictly causal StrategyEngine emitting validated RaceSnapshot frames.

Consumes `RaceEvent` items in chronological order (from historical archives, replay
clocks, or live OpenF1 streams) and scores ML-1 residual pace + OnlineACI, ML-2A rival
pit hazard, and SC-HAWKES Safety Car timing in real time.
"""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass, field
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
from f1_core.core.types import WET_COMPOUNDS, LapRecord
from f1_core.models.ml7_pace import ML7PaceBundle, _StintSeqTracker
from f1_core.models.pace_bayes import PriorParams
from f1_core.models.pace_hybrid import (
    CausalFeatureStream,
    HybridPaceBundle,
    OnlineACI,
    compute_hybrid_scale,
)
from f1_core.models.pit_policy import COMPOUND_VIABLE_LAPS, PitPolicyBundle, PitPolicyFeatures
from f1_core.models.sc_timing import NeuralHawkesBundle, SCTimingModelBundle


@dataclass
class _CarLiveState:
    last_lap: LapRecord
    stops_completed: int = 0
    pred_h1: float | None = None
    pred_h5: float | None = None
    pred_h5_hw80: float | None = None
    used_compounds: set[str] = field(default_factory=set)
    last_pit_lap: int = 0
    prev_gap_ahead: float = 0.0
    stuck_laps: int = 0
    recent_clean_laps: deque[float] = field(default_factory=lambda: deque(maxlen=6))


class StrategyEngine:
    """I/O-agnostic event-driven F1 strategy core (`RaceEvent -> RaceSnapshot`)."""

    def __init__(
        self,
        priors: PriorParams,
        hybrid_bundle: HybridPaceBundle | None = None,
        pit_policy: PitPolicyBundle | None = None,
        sc_timing: SCTimingModelBundle | None = None,
        ml7_bundle: ML7PaceBundle | None = None,
        neural_hawkes: NeuralHawkesBundle | None = None,
    ) -> None:
        self.priors = priors
        self.hybrid_bundle = hybrid_bundle
        self.pit_policy = pit_policy
        self.sc_timing = sc_timing
        self.ml7_bundle = ml7_bundle
        self.neural_hawkes = neural_hawkes
        self.stream = CausalFeatureStream(priors, pooling_mode="team_adaptive")
        self._ml7_tracker = _StintSeqTracker(stream=self.stream) if ml7_bundle is not None else None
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
        self._prev_sc_count = 0
        self._last_sc_end_lap: int | None = None
        self._leader_lap = 0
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
        self._prev_sc_count = 0
        self._last_sc_end_lap = None
        self._leader_lap = 0
        self._cars = {}
        self._recent_clean_laps.clear()
        self.stream.reset(circuit, self._total_laps)
        self._ml7_tracker = (
            _StintSeqTracker(stream=self.stream) if self.ml7_bundle is not None else None
        )
        self.penalties.reset()
        self._aci_h5 = OnlineACI(alpha=0.20, step_size=0.04, horizon=5)

    def observe(self, event: RaceEvent) -> None:
        self._as_of_ts = max(self._as_of_ts, event.event_ts)
        self.penalties.observe(event)

        if isinstance(event, WeatherEvent):
            self._track_temp = event.track_temp
            self._rainfall = event.rainfall
        elif isinstance(event, RaceControlEvent):
            prev_status = self._track_status
            next_status = classify_track_status_event(event.message, event.flag, prev_status)
            if next_status is not None:
                self._track_status = next_status
                if prev_status in ("SC", "VSC") and next_status == "GREEN":
                    self._prev_sc_count += 1
                    self._last_sc_end_lap = max(1, event.lap_number or self._leader_lap)
        elif isinstance(event, PitEvent):
            car = self._cars.get(event.pit.driver_number)
            if car is not None:
                car.stops_completed += 1
                car.last_pit_lap = event.pit.lap_number
        elif isinstance(event, LapEvent):
            self._handle_lap(event.lap)
        else:
            assert_never(event)

    def _handle_lap(self, lp: LapRecord) -> None:
        self._aci_h5.resolve_if_present(lp)
        ml7_obs = (
            self._ml7_tracker.observe(lp)
            if self._ml7_tracker is not None
            else (self.stream.observe(lp) and None)
        )
        if self._ml7_tracker is None and ml7_obs is None:
            pass
        self._track_temp = lp.track_temp
        self._rainfall = lp.rainfall
        self._leader_lap = max(self._leader_lap, lp.lap_number)
        if lp.is_clean:
            self._recent_clean_laps.append(lp.lap_duration)

        prev = self._cars.get(lp.driver_number)
        stops = prev.stops_completed if prev is not None else max(0, lp.stint_number - 1)
        stops = max(stops, lp.stint_number - 1)
        used = set(prev.used_compounds) if prev is not None else set()
        used.add(lp.compound.upper())
        last_pit = prev.last_pit_lap if prev is not None else 0
        if lp.is_pit_in:
            last_pit = lp.lap_number
        stuck = (prev.stuck_laps + 1) if (prev is not None and lp.gap_ahead_finish < 1.5) else 0
        prev_gap = prev.last_lap.gap_ahead_finish if prev is not None else lp.gap_ahead_finish
        recent_laps = (
            deque(prev.recent_clean_laps, maxlen=6) if prev is not None else deque(maxlen=6)
        )
        if lp.is_clean:
            recent_laps.append(lp.lap_duration)

        pred_h1: float | None = None
        pred_h5: float | None = None
        pred_h5_hw80: float | None = None

        b1 = self.stream.build_features(lp, 1)
        b5 = self.stream.build_features(lp, 5)
        if b1 is not None or b5 is not None:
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
                    if ml7_obs is not None and self.ml7_bundle is not None:
                        mu_ml7, sig_ml7 = self.ml7_bundle.predict_one(ml7_obs[0], ml7_obs[1])
                        if pred_h1 is not None:
                            pred_h1 = 0.65 * (ml7_obs[2] + float(mu_ml7[0])) + 0.35 * pred_h1
                        pred_h5 = 0.70 * (ml7_obs[3] + float(mu_ml7[2])) + 0.30 * pred_h5
                        if lp.is_clean:
                            hyb_scale5 = max(float(sig_ml7[2]), 0.20)
                            pred_h5_hw80 = self._aci_h5.register(
                                lp.driver_number,
                                lp.lap_number + 5,
                                pred_h5,
                                hyb_scale5,
                                stint_number=lp.stint_number,
                            )
                    elif lp.is_clean:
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
            used_compounds=used,
            last_pit_lap=last_pit,
            prev_gap_ahead=prev_gap,
            stuck_laps=stuck,
            recent_clean_laps=recent_laps,
        )

    def _predict_live_pit_prob(
        self,
        car: _CarLiveState,
        *,
        live_pos: int,
        ordered: list[_CarLiveState],
        deg_m: float,
        pit_loss_est: float,
    ) -> float | None:
        if self.pit_policy is None:
            return None
        lp = car.last_lap
        comp = lp.compound.upper()
        used_dry = sum(1 for c in ("SOFT", "MEDIUM", "HARD") if c in car.used_compounds)
        laps_rem = float(max(0, self._total_laps - lp.lap_number))
        lap_frac = float(np.clip(lp.lap_number / float(max(self._total_laps, 1)), 0.0, 1.0))

        gap_behind = 99.0
        if live_pos < len(ordered):
            gap_behind = max(0.0, ordered[live_pos].last_lap.finish_ts - lp.finish_ts)

        rival_ahead_pit = (
            1.0
            if (
                live_pos > 1
                and lp.lap_number - ordered[live_pos - 2].last_pit_lap <= 2
                and ordered[live_pos - 2].last_pit_lap > 0
            )
            else 0.0
        )
        rival_behind_pit = (
            1.0
            if (
                live_pos < len(ordered)
                and lp.lap_number - ordered[live_pos].last_pit_lap <= 2
                and ordered[live_pos].last_pit_lap > 0
            )
            else 0.0
        )
        teammate_pit = (
            1.0
            if any(
                other.last_lap.driver_number != lp.driver_number
                and other.last_lap.team_name == lp.team_name
                and other.last_pit_lap > 0
                and lp.lap_number - other.last_pit_lap <= 2
                for other in ordered
            )
            else 0.0
        )

        same_comp_cars = [o for o in ordered if o.last_lap.compound.upper() == comp]
        same_comp_pit_frac = (
            sum(1 for o in same_comp_cars if o.stops_completed > 0) / float(len(same_comp_cars))
            if same_comp_cars
            else 0.0
        )
        rejoin_ts = lp.finish_ts + pit_loss_est
        rejoin_cars = sum(
            1
            for o in ordered
            if o.last_lap.driver_number != lp.driver_number
            and abs(o.last_lap.finish_ts - rejoin_ts) <= 2.5
        )
        pace_drop = (
            float(car.recent_clean_laps[-1] - car.recent_clean_laps[0])
            if len(car.recent_clean_laps) >= 3
            else 0.0
        )
        proj_end_age = float(lp.tyre_age) + laps_rem
        viable_ceil = COMPOUND_VIABLE_LAPS.get(comp, 38.0)
        is_wet = comp in WET_COMPOUNDS
        viable_flag = 1.0 if ((used_dry >= 2 or is_wet) and proj_end_age <= viable_ceil) else 0.0
        laps_over_v = max(0.0, proj_end_age - viable_ceil)
        undercut_thr = (
            1.0
            if (
                (rival_ahead_pit > 0.5 and lp.gap_ahead_finish <= 4.5)
                or (rival_behind_pit > 0.5 and gap_behind <= 4.5)
            )
            else 0.0
        )
        rejoin_gaps = [
            abs(o.last_lap.finish_ts - rejoin_ts)
            for o in ordered
            if o.last_lap.driver_number != lp.driver_number
        ]
        gap_pack = float(min(min(rejoin_gaps), 15.0)) if rejoin_gaps else 10.0

        feats = PitPolicyFeatures(
            tyre_age=float(lp.tyre_age),
            stint_lap=float(lp.stint_lap),
            stint_number=float(max(1, car.stops_completed + 1)),
            lap_fraction=lap_frac,
            laps_remaining=laps_rem,
            comp_soft=1.0 if comp == "SOFT" else 0.0,
            comp_medium=1.0 if comp == "MEDIUM" else 0.0,
            comp_hard=1.0 if comp == "HARD" else 0.0,
            is_wet_compound=1.0 if is_wet else 0.0,
            used_two_dry_compounds=1.0 if used_dry >= 2 else 0.0,
            m1_slope_mean=deg_m,
            pace_drop_last_3=float(np.clip(pace_drop, -3.0, 5.0)),
            is_neutralized_now=1.0 if self._track_status in ("SC", "VSC", "RED") else 0.0,
            rainfall=1.0 if self._rainfall > 0 else 0.0,
            track_temp=float(self._track_temp),
            race_position=float(live_pos),
            gap_ahead_finish=float(max(0.0, lp.gap_ahead_finish)),
            gap_ahead_delta=float(np.clip(lp.gap_ahead_finish - car.prev_gap_ahead, -10.0, 10.0)),
            stuck_in_traffic_laps=float(car.stuck_laps),
            gap_behind_prev_lap=float(min(gap_behind, 60.0)),
            rival_ahead_pitted_recent=rival_ahead_pit,
            rival_behind_pitted_recent=rival_behind_pit,
            teammate_pitted_recent=teammate_pit,
            field_same_comp_pit_frac=float(np.clip(same_comp_pit_frac, 0.0, 1.0)),
            rejoin_traffic_cars=float(rejoin_cars),
            used_soft=1.0 if "SOFT" in car.used_compounds else 0.0,
            used_medium=1.0 if "MEDIUM" in car.used_compounds else 0.0,
            used_hard=1.0 if "HARD" in car.used_compounds else 0.0,
            used_wet_compound_ever=1.0
            if any(c in WET_COMPOUNDS for c in car.used_compounds)
            else 0.0,
            stops_completed=float(car.stops_completed),
            projected_end_tyre_age=proj_end_age,
            viable_to_end_flag=viable_flag,
            laps_over_viable=laps_over_v,
            undercut_threat=undercut_thr,
            gap_to_pit_loss_pack=gap_pack,
        )
        return round(self.pit_policy.predict(feats).pit_next_lap_prob, 4)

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
            pit_prob = self._predict_live_pit_prob(
                c,
                live_pos=live_pos,
                ordered=ordered,
                deg_m=deg_m if deg_m is not None else 0.06,
                pit_loss_est=pit_loss_est,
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
                    pit_next_lap_prob=pit_prob,
                )
            )

        laps_since_sc = (
            max(0, leader_lap - self._last_sc_end_lap)
            if (self._prev_sc_count > 0 and self._last_sc_end_lap is not None)
            else None
        )
        sc_next5: float | None = None
        sc_rem: float | None = None
        sc_mode: int | None = None
        sc_med: int | None = None
        if self.sc_timing is not None:
            sc_fc = self.sc_timing.forecast(
                circuit=self._circuit,
                current_lap=leader_lap,
                total_laps=self._total_laps,
                rainfall=self._rainfall,
                prev_sc_count=self._prev_sc_count,
                laps_since_last_sc=laps_since_sc,
                neural_hawkes=self.neural_hawkes,
            )
            sc_next5 = sc_fc.prob_next_5_laps
            sc_rem = sc_fc.prob_any_remaining
            sc_mode = sc_fc.most_likely_lap
            sc_med = sc_fc.median_next_lap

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
            sc_hazard_next5=sc_next5,
            sc_prob_remaining=sc_rem,
            prev_sc_count=self._prev_sc_count,
            laps_since_last_sc=laps_since_sc,
            sc_most_likely_lap=sc_mode,
            sc_median_next_lap=sc_med,
            cars=car_snaps,
        )
