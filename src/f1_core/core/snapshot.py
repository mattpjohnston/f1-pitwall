"""Versioned, Pydantic-validated RaceSnapshot output contract.

Consumed identically by offline evaluation scripts, static portfolio replay bundles
(e.g., mattpjohnston.com), and any future live WebSocket/FastAPI app backend.
"""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, ConfigDict, Field

SNAPSHOT_SCHEMA_VERSION = "0.1.0"
TrackStatus = Literal["GREEN", "VSC", "SC", "RED"]


def classify_track_status_event(
    message: str,
    flag: str = "",
    current: TrackStatus = "GREEN",
    allow_sc_in_lap: bool = True,
) -> TrackStatus | None:
    """Classify an FIA race-control event into a new TrackStatus transition, if any."""
    flag_u = flag.strip().upper()
    msg_u = message.strip().upper()

    is_red_deployment = (
        "INFRINGEMENT" not in msg_u
        and "NOTED" not in msg_u
        and "UNDER INVESTIGATION" not in msg_u
        and (flag_u == "RED" or msg_u == "RED FLAG" or msg_u.startswith("RED FLAG"))
    )
    if is_red_deployment:
        return "RED" if current != "RED" else None

    if "VIRTUAL SAFETY CAR DEPLOYED" in msg_u and current == "GREEN":
        return "VSC"

    if "SAFETY CAR DEPLOYED" in msg_u and "VIRTUAL" not in msg_u and current in ("GREEN", "VSC"):
        return "SC"

    if current == "RED":
        if "SESSION STARTED" in msg_u or "GREEN LIGHT" in msg_u:
            return "GREEN"
        return None

    if current == "VSC":
        if "VIRTUAL SAFETY CAR ENDING" in msg_u or "TRACK CLEAR" in msg_u or "GREEN LIGHT" in msg_u:
            return "GREEN"
        return None

    if current == "SC":
        if "TRACK CLEAR" in msg_u or "GREEN LIGHT" in msg_u:
            return "GREEN"
        if allow_sc_in_lap and "SAFETY CAR IN THIS LAP" in msg_u and "VIRTUAL" not in msg_u:
            return "GREEN"
        return None

    return None


class CarSnapshot(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    driver_number: int = Field(ge=1, le=99)
    driver_code: str = Field(min_length=1, max_length=8)
    team_name: str = Field(min_length=1)
    lap_number: int = Field(ge=0)
    live_position: int = Field(ge=1, le=25)
    pit_corrected_position: int = Field(ge=1, le=25)
    stops_completed: int = Field(ge=0)
    compound: str = Field(min_length=1)
    tyre_age: int = Field(ge=0)
    gap_to_leader_s: float = Field(ge=0.0, allow_inf_nan=False)
    gap_ahead_s: float = Field(ge=0.0, allow_inf_nan=False)
    unserved_penalty_s: float = Field(ge=0.0, allow_inf_nan=False)
    deg_slope_mean: float | None = Field(default=None, allow_inf_nan=False)
    deg_slope_std: float | None = Field(default=None, ge=0.0, allow_inf_nan=False)
    pred_lap_h1_s: float | None = Field(default=None, gt=0.0, allow_inf_nan=False)
    pred_lap_h5_s: float | None = Field(default=None, gt=0.0, allow_inf_nan=False)
    pred_lap_h5_hw80_s: float | None = Field(default=None, ge=0.0, allow_inf_nan=False)
    pit_next_lap_prob: float | None = Field(default=None, ge=0.0, le=1.0, allow_inf_nan=False)
    cliff_prob_next3: float | None = Field(default=None, ge=0.0, le=1.0, allow_inf_nan=False)
    sim_finish_pos_p50: float | None = Field(default=None, ge=1.0, le=25.0, allow_inf_nan=False)
    sim_finish_pos_p10: float | None = Field(default=None, ge=1.0, le=25.0, allow_inf_nan=False)
    sim_finish_pos_p90: float | None = Field(default=None, ge=1.0, le=25.0, allow_inf_nan=False)


class RaceSnapshot(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    schema_version: str = Field(default=SNAPSHOT_SCHEMA_VERSION, min_length=1)
    session_key: int = Field(ge=1)
    year: int = Field(ge=2018, le=2035)
    circuit: str = Field(min_length=1)
    as_of_ts: float = Field(allow_inf_nan=False)
    leader_lap: int = Field(ge=0)
    total_laps: int = Field(ge=1)
    track_status: TrackStatus
    track_temp: float = Field(ge=-20.0, le=90.0, allow_inf_nan=False)
    rainfall: int = Field(ge=0, le=1)
    sc_hazard_next5: float | None = Field(default=None, ge=0.0, le=1.0, allow_inf_nan=False)
    sc_prob_remaining: float | None = Field(default=None, ge=0.0, le=1.0, allow_inf_nan=False)
    prev_sc_count: int = Field(default=0, ge=0)
    laps_since_last_sc: int | None = Field(default=None, ge=0)
    sc_most_likely_lap: int | None = Field(default=None, ge=1)
    sc_median_next_lap: int | None = Field(default=None, ge=1)
    cars: list[CarSnapshot] = Field(default_factory=list)

    def to_json_str(self) -> str:
        return self.model_dump_json()


def compute_pit_corrected_positions(
    cars: list[tuple[int, int, float, int, float]],
    pit_loss_s: float,
    ref_lap_s: float = 90.0,
) -> dict[int, int]:
    """Rank cars by virtual race time adjusted for remaining pit stops and penalties.

    Each input tuple is (driver_number, lap_number, finish_ts, stops_completed, unserved_penalty_s).
    Cars with fewer stops than the highest stop count among lead-lap runners receive
    `(target_stops - stops_completed) * pit_loss_s` virtual time, plus any unserved time penalty.
    Cars straddling the `max_lap` boundary (within one reference lap of the leader) are compared
    on the same time axis so P1's crossing does not artificially lock out pitted trailers.
    """
    if not cars:
        return {}
    safe_ref_lap = max(ref_lap_s, 30.0)
    max_lap = max(c[1] for c in cars)
    lead_cars = [c for c in cars if c[1] == max_lap]
    leader_fin_ts = min(c[2] for c in lead_cars)
    lead_lap_stops = [c[3] for c in cars if c[1] >= max_lap - 1]
    target_stops = max(lead_lap_stops) if lead_lap_stops else max(c[3] for c in cars)

    scored: list[tuple[int, float, int]] = []
    for dn, ln, fin_ts, stops, pen_s in cars:
        extra_stops = max(0, target_stops - stops)
        lap_deficit = max(0, max_lap - ln)
        virtual_ts = fin_ts + lap_deficit * safe_ref_lap + extra_stops * pit_loss_s + pen_s
        is_straddling_lead = lap_deficit == 1 and (fin_ts + safe_ref_lap * 1.05) >= leader_fin_ts
        lap_bucket = 0 if (lap_deficit == 0 or is_straddling_lead) else lap_deficit
        scored.append((lap_bucket, virtual_ts, dn))

    scored.sort(key=lambda x: (x[0], x[1], x[2]))
    return {dn: rank for rank, (_, _, dn) in enumerate(scored, start=1)}
