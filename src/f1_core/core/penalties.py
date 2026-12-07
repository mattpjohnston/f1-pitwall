"""Deterministic, strictly causal FIA race_control time-penalty tracker."""

from __future__ import annotations

import re
from dataclasses import dataclass

from f1_core.core.events import PitEvent, RaceControlEvent, RaceEvent
from f1_core.core.snapshot import TrackStatus, classify_track_status_event

_PENALTY_RE = re.compile(
    r"(?P<sec>\d+)\s+SECOND\s+(?P<kind>TIME|STOP/GO|STOP-AND-GO)\s+PENALTY\s+FOR\s+CAR\s+(?P<car>\d+)",
    re.IGNORECASE,
)
_DRIVE_THROUGH_RE = re.compile(
    r"DRIVE\s+THROUGH\s+PENALTY\s+FOR\s+CAR\s+(?P<car>\d+)",
    re.IGNORECASE,
)


@dataclass(frozen=True)
class ActivePenalty:
    driver_number: int
    seconds: float
    kind: str  # TIME | STOP/GO | DRIVE_THROUGH
    issued_ts: float
    issued_lap: int | None
    message: str


class CausalPenaltyTracker:
    """Tracks unserved in-race time penalties strictly from past race_control & pit events."""

    def __init__(self) -> None:
        self._active: dict[int, list[ActivePenalty]] = {}
        self._history: list[ActivePenalty] = []
        self._track_status: TrackStatus = "GREEN"

    def reset(self) -> None:
        self._active = {}
        self._history = []
        self._track_status = "GREEN"

    def observe(self, event: RaceEvent) -> None:
        if isinstance(event, RaceControlEvent):
            self._handle_rc(event)
        elif isinstance(event, PitEvent):
            self._handle_pit(event)

    def _handle_rc(self, ev: RaceControlEvent) -> None:
        next_status = classify_track_status_event(ev.message, ev.flag, self._track_status)
        if next_status is not None:
            self._track_status = next_status

        msg_u = ev.message.upper()
        if "PENALTY" not in msg_u:
            return
        if "NOTED" in msg_u or "UNDER INVESTIGATION" in msg_u:
            return

        m = _PENALTY_RE.search(msg_u)
        if m is not None:
            car = int(m.group("car"))
            sec = float(m.group("sec"))
            kind_raw = m.group("kind").upper()
            kind = "STOP/GO" if kind_raw == "STOP-AND-GO" else kind_raw
        else:
            m_dt = _DRIVE_THROUGH_RE.search(msg_u)
            if m_dt is None:
                return
            car = int(m_dt.group("car"))
            sec = 0.0
            kind = "DRIVE_THROUGH"

        # FIA announces "PENALTY SERVED - ..." after serving.
        if (
            "PENALTY SERVED" in msg_u
            or "DELETED" in msg_u
            or "RESCINDED" in msg_u
            or "CANCELLED" in msg_u
        ):
            self._clear_matching(car, sec, kind)
            return

        pen = ActivePenalty(
            driver_number=car,
            seconds=sec,
            kind=kind,
            issued_ts=ev.event_ts,
            issued_lap=ev.lap_number,
            message=ev.message,
        )
        self._active.setdefault(car, []).append(pen)
        self._history.append(pen)

    def _handle_pit(self, ev: PitEvent) -> None:
        if self._track_status == "RED":
            return
        car = ev.pit.driver_number
        pending = self._active.get(car)
        if pending is None or len(pending) == 0:
            return
        # `pit_ts` is pit-exit; subtract `lane_duration` for causal pit-entry timestamp.
        pit_entry_ts = ev.pit.pit_ts - max(ev.pit.lane_duration, 0.0)
        is_pure_drive_through = (
            ev.pit.stop_duration is None
            and ev.pit.compound_before != "UNKNOWN"
            and ev.pit.compound_before == ev.pit.compound_after
        )
        remaining = [
            p
            for p in pending
            if p.issued_ts >= pit_entry_ts
            or (p.kind == "DRIVE_THROUGH" and not is_pure_drive_through)
        ]
        if remaining:
            self._active[car] = remaining
        else:
            self._active.pop(car, None)

    def _clear_matching(self, car: int, seconds: float, kind: str) -> None:
        pending = self._active.get(car)
        if pending is None or len(pending) == 0:
            return
        for idx, p in enumerate(pending):
            if p.kind == kind and abs(p.seconds - seconds) < 0.5:
                del pending[idx]
                break
        if not pending:
            self._active.pop(car, None)

    def unserved_seconds(self, driver_number: int) -> float:
        return sum(p.seconds for p in self._active.get(driver_number, []))

    def has_unserved_drive_through(self, driver_number: int) -> bool:
        return any(p.kind == "DRIVE_THROUGH" for p in self._active.get(driver_number, []))

    def active_penalties(self, driver_number: int) -> tuple[ActivePenalty, ...]:
        return tuple(self._active.get(driver_number, []))

    @property
    def all_issued_penalties(self) -> tuple[ActivePenalty, ...]:
        return tuple(self._history)
