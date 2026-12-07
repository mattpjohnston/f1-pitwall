"""Typed race data loader and strictly causal lap timeline builder."""

from __future__ import annotations

import bisect
from collections import deque
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Literal

import numpy as np

from f1_core.core.events import (
    EVENT_KIND_ORDER,
    LapEvent,
    PitEvent,
    RaceControlEvent,
    RaceEvent,
    WeatherEvent,
)
from f1_core.core.snapshot import TrackStatus, classify_track_status_event
from f1_core.core.types import (
    WET_COMPOUNDS,
    LapRecord,
    NeutralizedInterval,
    PitStopRecord,
    RaceData,
    RaceSpec,
)
from f1_core.ingest.schemas import (
    RawLapPayload,
    RawPitPayload,
    RawRaceControlPayload,
    RawStintPayload,
    load_drivers_json,
    load_laps_json,
    load_pits_json,
    load_race_control_json,
    load_stints_json,
    load_weather_json,
)


@dataclass(frozen=True)
class _PrelimLap:
    driver_number: int
    lap_number: int
    start_ts: float
    finish_ts: float
    lap_duration: float
    is_pit_out: bool
    duration_s1: float | None
    duration_s2: float | None
    duration_s3: float | None
    i1_speed: float | None
    i2_speed: float | None
    st_speed: float | None


def _race_dir(spec: RaceSpec, data_dir: Path) -> Path:
    return data_dir / f"{spec.year}_{spec.session_key}_{spec.circuit.replace(' ', '_')}"


def _extract_neutralized_intervals(
    race_control: list[RawRaceControlPayload],
    session_end_ts: float,
) -> list[NeutralizedInterval]:
    events: list[tuple[float, str, str]] = []
    for row in race_control:
        if row.date is not None and row.message is not None and row.message != "":
            events.append((row.date.timestamp(), row.message.upper(), (row.flag or "").upper()))
    events.sort(key=lambda x: x[0])

    intervals: list[NeutralizedInterval] = []
    active_kind: Literal["SC", "VSC", "RED"] | None = None
    active_start: float | None = None
    sc_in_lap_ts: float | None = None

    for ts, msg, flag in events:
        if (
            active_kind == "SC"
            and active_start is not None
            and sc_in_lap_ts is not None
            and ts - sc_in_lap_ts > 140.0
        ):
            intervals.append(NeutralizedInterval("SC", active_start, sc_in_lap_ts + 95.0))
            active_kind = None
            active_start = None
            sc_in_lap_ts = None

        current_status: TrackStatus = active_kind if active_kind is not None else "GREEN"
        next_status = classify_track_status_event(
            msg, flag=flag, current=current_status, allow_sc_in_lap=False
        )

        if next_status in ("RED", "VSC", "SC"):
            if active_kind is not None and active_start is not None:
                intervals.append(NeutralizedInterval(active_kind, active_start, ts))
            active_kind = next_status
            active_start = ts
            sc_in_lap_ts = None
        elif (
            active_kind == "SC"
            and sc_in_lap_ts is None
            and "SAFETY CAR IN THIS LAP" in msg
            and "VIRTUAL" not in msg
        ):
            sc_in_lap_ts = ts
        elif next_status == "GREEN" and active_kind is not None and active_start is not None:
            end_ts = ts + 20.0 if active_kind == "VSC" else ts
            intervals.append(NeutralizedInterval(active_kind, active_start, end_ts))
            active_kind = None
            active_start = None
            sc_in_lap_ts = None

    if active_kind is not None and active_start is not None:
        if active_kind == "SC" and sc_in_lap_ts is not None:
            end_ts = min(session_end_ts, sc_in_lap_ts + 95.0)
        else:
            end_ts = session_end_ts
        intervals.append(NeutralizedInterval(active_kind, active_start, end_ts))

    return intervals


def _overlaps_neutralized(
    start_ts: float,
    finish_ts: float,
    intervals: list[NeutralizedInterval],
) -> bool:
    return any(start_ts <= iv.end_ts and finish_ts >= iv.start_ts for iv in intervals)


def _overlaps_red(
    start_ts: float,
    finish_ts: float,
    intervals: list[NeutralizedInterval],
) -> bool:
    return any(
        iv.kind == "RED" and start_ts <= iv.end_ts and finish_ts >= iv.start_ts for iv in intervals
    )


def _infer_pits_from_stints_and_laps(
    stints_by_driver: dict[int, list[RawStintPayload]],
    prelim_by_driver: dict[int, dict[int, _PrelimLap]],
    neutralized: list[NeutralizedInterval],
    median_clean: float,
) -> list[RawPitPayload]:
    """Infer causal PitStop payloads from stint transitions + out-laps when pit.json is empty."""
    inferred: list[RawPitPayload] = []
    seen: set[tuple[int, int]] = set()
    for dn, stints in sorted(stints_by_driver.items()):
        dlaps = prelim_by_driver.get(dn, {})
        for idx in range(1, len(stints)):
            curr = stints[idx]
            c_start = curr.lap_start or 1
            pit_lap: int | None = None
            for cand in (c_start, c_start + 1, c_start - 1):
                if cand >= 2 and cand in dlaps and dlaps[cand].is_pit_out:
                    pit_lap = cand - 1
                    break
            if pit_lap is None and c_start >= 2:
                pit_lap = c_start - 1
            if pit_lap is None or pit_lap < 1 or (dn, pit_lap) in seen:
                continue

            in_lap = dlaps.get(pit_lap)
            out_lap = dlaps.get(pit_lap + 1)
            if in_lap is not None:
                pit_ts = in_lap.finish_ts
            elif out_lap is not None:
                pit_ts = out_lap.start_ts
            else:
                continue

            lane_dur = 22.0
            if (
                in_lap is not None
                and out_lap is not None
                and not _overlaps_red(in_lap.start_ts, in_lap.finish_ts, neutralized)
                and not _overlaps_red(out_lap.start_ts, out_lap.finish_ts, neutralized)
            ):
                est = (in_lap.lap_duration + out_lap.lap_duration) - 2.0 * median_clean
                if 12.0 <= est <= 40.0:
                    lane_dur = float(est)

            seen.add((dn, pit_lap))
            inferred.append(
                RawPitPayload(
                    driver_number=dn,
                    lap_number=pit_lap,
                    date=datetime.fromtimestamp(pit_ts, tz=UTC),
                    lane_duration=lane_dur,
                    pit_duration=lane_dur,
                    stop_duration=None,
                )
            )
    return inferred


def load_race(spec: RaceSpec, data_dir: Path) -> RaceData:
    rdir = _race_dir(spec, data_dir)
    raw_laps = load_laps_json(rdir / "laps.json")
    raw_stints = load_stints_json(rdir / "stints.json")
    raw_pits = load_pits_json(rdir / "pit.json")
    raw_rc = load_race_control_json(rdir / "race_control.json")
    raw_weather = load_weather_json(rdir / "weather.json")
    raw_drivers = load_drivers_json(rdir / "drivers.json")

    driver_meta: dict[int, tuple[str, str]] = {
        d.driver_number: (d.name_acronym or str(d.driver_number), d.team_name or "Unknown")
        for d in raw_drivers
    }

    stints_by_driver: dict[int, list[RawStintPayload]] = {}
    for s in raw_stints:
        stints_by_driver.setdefault(s.driver_number, []).append(s)
    for stints in stints_by_driver.values():
        stints.sort(key=lambda x: x.stint_number)

    weather_pairs: list[tuple[float, tuple[float, float, int]]] = [
        (w.date.timestamp(), (w.track_temperature, w.air_temperature, w.rainfall))
        for w in raw_weather
        if w.date is not None
    ]
    weather_pairs.sort(key=lambda item: item[0])
    weather_ts = [item[0] for item in weather_pairs]
    weather_rows = [item[1] for item in weather_pairs]

    def lookup_weather(ts: float) -> tuple[float, float, int]:
        if not weather_ts:
            return (30.0, 22.0, 0)
        idx = bisect.bisect_right(weather_ts, ts) - 1
        if idx < 0:
            return (30.0, 22.0, 0)
        return weather_rows[idx]

    laps_by_driver: dict[int, list[RawLapPayload]] = {}
    for row in raw_laps:
        laps_by_driver.setdefault(row.driver_number, []).append(row)
    for drows in laps_by_driver.values():
        drows.sort(key=lambda r: r.lap_number)

    prelim: list[_PrelimLap] = []
    max_finish_ts = 0.0
    max_lap = 0

    for dn, drows in laps_by_driver.items():
        starts = {r.lap_number: r.date_start.timestamp() for r in drows if r.date_start is not None}
        for r in drows:
            if r.lap_duration is None or r.lap_duration <= 30.0 or r.lap_duration > 600.0:
                continue
            st = starts.get(r.lap_number)
            if st is None and (r.lap_number + 1) in starts:
                st = starts[r.lap_number + 1] - r.lap_duration
            if st is None:
                continue
            fin = st + r.lap_duration
            max_finish_ts = max(max_finish_ts, fin)
            max_lap = max(max_lap, r.lap_number)
            prelim.append(
                _PrelimLap(
                    driver_number=dn,
                    lap_number=r.lap_number,
                    start_ts=st,
                    finish_ts=fin,
                    lap_duration=r.lap_duration,
                    is_pit_out=r.is_pit_out_lap,
                    duration_s1=r.duration_sector_1,
                    duration_s2=r.duration_sector_2,
                    duration_s3=r.duration_sector_3,
                    i1_speed=r.i1_speed,
                    i2_speed=r.i2_speed,
                    st_speed=r.st_speed,
                )
            )

    neutralized = _extract_neutralized_intervals(raw_rc, max_finish_ts + 1.0)

    if not raw_pits and stints_by_driver:
        prelim_by_driver: dict[int, dict[int, _PrelimLap]] = {}
        prelim_clean_durs: list[float] = []
        for r in prelim:
            prelim_by_driver.setdefault(r.driver_number, {})[r.lap_number] = r
            if (
                not r.is_pit_out
                and 45.0 <= r.lap_duration <= 165.0
                and not _overlaps_neutralized(r.start_ts, r.finish_ts, neutralized)
            ):
                prelim_clean_durs.append(r.lap_duration)
        prelim_median = float(np.median(prelim_clean_durs)) if prelim_clean_durs else 90.0
        raw_pits = _infer_pits_from_stints_and_laps(
            stints_by_driver, prelim_by_driver, neutralized, prelim_median
        )

    pit_by_driver_lap: dict[tuple[int, int], RawPitPayload] = {
        (p.driver_number, p.lap_number): p for p in raw_pits
    }

    crossings_by_lap_raw: dict[int, list[tuple[float, int]]] = {}
    for r in prelim:
        crossings_by_lap_raw.setdefault(r.lap_number, []).append((r.finish_ts, r.driver_number))
    crossings_by_lap: dict[int, tuple[list[tuple[float, int]], list[float]]] = {}
    for ln, entries in crossings_by_lap_raw.items():
        entries.sort(key=lambda x: (x[0], x[1]))
        crossings_by_lap[ln] = (entries, [e[0] for e in entries])

    def gap_to_car_ahead(ts: float, driver_number: int, lap_number: int) -> float:
        pair = crossings_by_lap.get(lap_number)
        if pair is None:
            return 30.0
        entries, ts_list = pair
        idx = bisect.bisect_right(ts_list, ts) - 1
        while idx >= 0:
            c_ts, c_dn = entries[idx]
            if c_dn != driver_number:
                return float(min(max(ts - c_ts, 0.0), 30.0))
            idx -= 1
        return 30.0

    lap_pos: dict[tuple[int, int], int] = {}
    for ln, (entries, _) in crossings_by_lap.items():
        for pos, (_, dn) in enumerate(entries, start=1):
            lap_pos[(dn, ln)] = pos

    def lookup_stint(dn: int, ln: int, is_pit_in: bool) -> tuple[int, str, int, int]:
        stints = stints_by_driver.get(dn, [])
        chosen_idx = -1
        for idx, s in enumerate(stints):
            if (s.lap_start or 1) <= ln:
                chosen_idx = idx
            else:
                break
        if chosen_idx < 0:
            return (1, "UNKNOWN", ln, ln - 1)
        chosen = stints[chosen_idx]
        # Case-1 circuits set next_stint.lap_start == pit_lap; in-lap stays on prior tyres.
        if is_pit_in and chosen_idx > 0 and (chosen.lap_start or 1) == ln:
            chosen = stints[chosen_idx - 1]
        s_start = chosen.lap_start or 1
        age0 = chosen.tyre_age_at_start or 0
        comp = (chosen.compound or "UNKNOWN").upper()
        return (chosen.stint_number, comp, max(1, ln - s_start + 1), max(0, age0 + ln - s_start))

    # Replay chronologically by finish_ts so `is_clean` never peeks at future laps.
    prelim.sort(key=lambda x: (x.finish_ts, x.driver_number))
    clean_window: deque[float] = deque(maxlen=40)
    current_wet_regime = False
    regime_shift_streak = 0

    lap_records: list[LapRecord] = []
    has_rain = False
    for r in prelim:
        code, team = driver_meta.get(r.driver_number, (str(r.driver_number), "Unknown"))
        is_pit_in = (r.driver_number, r.lap_number) in pit_by_driver_lap
        stint_num, comp, stint_lap, tyre_age = lookup_stint(
            r.driver_number, r.lap_number, is_pit_in
        )
        is_pit_out = not is_pit_in and (
            r.is_pit_out
            or (r.driver_number, r.lap_number - 1) in pit_by_driver_lap
            or (stint_num > 1 and stint_lap == 1)
        )
        is_neut = _overlaps_neutralized(r.start_ts, r.finish_ts, neutralized)
        t_temp, a_temp, rain = lookup_weather(r.finish_ts)
        is_wet = rain > 0 or comp in WET_COMPOUNDS
        if is_wet:
            has_rain = True

        eligible = r.lap_number > 1 and not is_pit_in and not is_pit_out and not is_neut
        if eligible:
            if is_wet != current_wet_regime:
                regime_shift_streak += 1
                if regime_shift_streak >= 3:
                    current_wet_regime = is_wet
                    regime_shift_streak = 0
                    clean_window.clear()
            else:
                regime_shift_streak = 0

        if not eligible:
            is_clean = False
        elif len(clean_window) < 10:
            is_clean = 45.0 <= r.lap_duration <= 165.0
        else:
            ref_p35 = float(np.percentile(clean_window, 35))
            mult = 1.22 if is_wet else 1.15
            is_clean = r.lap_duration <= ref_p35 * mult

        if is_clean:
            clean_window.append(r.lap_duration)

        lap_records.append(
            LapRecord(
                session_key=spec.session_key,
                year=spec.year,
                circuit=spec.circuit,
                driver_number=r.driver_number,
                driver_code=code,
                team_name=team,
                lap_number=r.lap_number,
                start_ts=r.start_ts,
                finish_ts=r.finish_ts,
                lap_duration=r.lap_duration,
                stint_number=stint_num,
                compound=comp,
                stint_lap=stint_lap,
                tyre_age=tyre_age,
                is_pit_in=is_pit_in,
                is_pit_out=is_pit_out,
                is_neutralized=is_neut,
                is_clean=is_clean,
                gap_ahead_start=gap_to_car_ahead(r.start_ts, r.driver_number, r.lap_number - 1),
                gap_ahead_finish=gap_to_car_ahead(r.finish_ts, r.driver_number, r.lap_number),
                track_temp=t_temp,
                air_temp=a_temp,
                rainfall=rain,
                race_position_finish=lap_pos.get((r.driver_number, r.lap_number), 20),
                duration_s1=r.duration_s1,
                duration_s2=r.duration_s2,
                duration_s3=r.duration_s3,
                i1_speed=r.i1_speed,
                i2_speed=r.i2_speed,
                st_speed=r.st_speed,
            )
        )

    clean_durs = [lp.lap_duration for lp in lap_records if lp.is_clean]
    median_clean = float(np.median(clean_durs)) if clean_durs else 90.0

    pits_by_driver: dict[int, list[RawPitPayload]] = {}
    for p in raw_pits:
        pits_by_driver.setdefault(p.driver_number, []).append(p)
    next_pit_lap_map: dict[tuple[int, int], int | None] = {}
    for dn, plist in pits_by_driver.items():
        plist_sorted = sorted(plist, key=lambda x: x.lap_number)
        for idx, p in enumerate(plist_sorted):
            nxt = plist_sorted[idx + 1].lap_number if idx + 1 < len(plist_sorted) else None
            next_pit_lap_map[(dn, p.lap_number)] = nxt

    pit_records: list[PitStopRecord] = []
    for p in raw_pits:
        lane = p.lane_duration if p.lane_duration is not None else p.pit_duration
        if p.date is None or lane is None:
            continue
        pts = p.date.timestamp()
        code, _ = driver_meta.get(p.driver_number, (str(p.driver_number), "Unknown"))
        comp_before, comp_after, age_before = resolve_pit_compounds(
            stints_by_driver.get(p.driver_number, []),
            p.lap_number,
            next_pit_lap=next_pit_lap_map.get((p.driver_number, p.lap_number)),
        )
        # OpenF1 `pit.date` is pit-exit; check neutralization across [pit_entry, pit_exit].
        is_neut = _overlaps_neutralized(pts - max(lane, 0.0), pts, neutralized)
        pit_records.append(
            PitStopRecord(
                session_key=spec.session_key,
                year=spec.year,
                circuit=spec.circuit,
                driver_number=p.driver_number,
                driver_code=code,
                lap_number=p.lap_number,
                pit_ts=pts,
                lane_duration=lane,
                stop_duration=p.stop_duration,
                is_neutralized=is_neut,
                compound_before=comp_before,
                compound_after=comp_after,
                tyre_age_before=age_before,
            )
        )
    pit_records.sort(key=lambda x: x.pit_ts)

    return RaceData(
        spec=spec,
        total_laps=max_lap,
        laps=lap_records,
        pits=pit_records,
        neutralized=neutralized,
        has_rain=has_rain,
        median_clean_lap=median_clean,
    )


def resolve_pit_compounds(
    stints: list[RawStintPayload],
    pit_lap: int,
    next_pit_lap: int | None = None,
) -> tuple[str, str, int]:
    """Match a pit stop to (compound_before, compound_after, tyre_age_before).

    Handles two OpenF1 stint-indexing conventions without jumping across later pit stops:
    1) Tracks where the pit entry/box precedes the finish line so the new stint's
       `lap_start` equals `pit_lap`.
    2) Races where OpenF1 delays `next_stint.lap_start` by 2-4 laps after `pit_lap`.
    """
    if not stints:
        return ("UNKNOWN", "UNKNOWN", max(0, pit_lap - 1))

    ordered = sorted(stints, key=lambda s: (s.stint_number, s.lap_start or 1))
    # Case 1: New stint begins right on pit_lap.
    for idx in range(1, len(ordered)):
        curr = ordered[idx]
        if (curr.lap_start or 1) == pit_lap:
            prev = ordered[idx - 1]
            p_start = prev.lap_start or 1
            p_age0 = prev.tyre_age_at_start or 0
            age_before = max(0, p_age0 + max(0, (pit_lap - 1) - p_start))
            return (
                (prev.compound or "UNKNOWN").upper(),
                (curr.compound or "UNKNOWN").upper(),
                age_before,
            )

    # Case 2: Standard pit-in on pit_lap; find active stint before and next stint after.
    before_idx = 0
    for idx, s in enumerate(ordered):
        if (s.lap_start or 1) <= pit_lap:
            before_idx = idx
        else:
            break
    before = ordered[before_idx]
    b_start = before.lap_start or 1
    b_age0 = before.tyre_age_at_start or 0
    age_before = max(0, b_age0 + max(0, pit_lap - b_start))

    after_idx = before_idx
    for idx, s in enumerate(ordered):
        if (s.lap_start or 1) <= pit_lap + 1:
            after_idx = idx
        else:
            break
    if after_idx == before_idx and before_idx + 1 < len(ordered):
        nxt = ordered[before_idx + 1]
        scan_cap = pit_lap + 10
        if next_pit_lap is not None:
            scan_cap = min(scan_cap, next_pit_lap - 1)
        if (nxt.lap_start or 1) <= scan_cap:
            after_idx = before_idx + 1
    after = ordered[after_idx]
    return (
        (before.compound or "UNKNOWN").upper(),
        (after.compound or "UNKNOWN").upper(),
        age_before,
    )


def build_event_stream(race: RaceData, data_dir: Path | None = None) -> list[RaceEvent]:
    """Build a strictly timestamp-ordered stream of all causal race events from cached JSON."""
    events: list[RaceEvent] = [LapEvent(event_ts=lp.finish_ts, lap=lp) for lp in race.laps]
    events.extend(PitEvent(event_ts=p.pit_ts, pit=p) for p in race.pits)

    if data_dir is not None:
        rdir = (
            data_dir
            / f"{race.spec.year}_{race.spec.session_key}_{race.spec.circuit.replace(' ', '_')}"
        )
        rc_path = rdir / "race_control.json"
        if rc_path.exists():
            for row in load_race_control_json(rc_path):
                if row.date is None:
                    continue
                events.append(
                    RaceControlEvent(
                        event_ts=row.date.timestamp(),
                        lap_number=row.lap_number,
                        category=row.category or "",
                        flag=row.flag or "",
                        message=row.message or "",
                    )
                )
        w_path = rdir / "weather.json"
        if w_path.exists():
            for w in load_weather_json(w_path):
                if w.date is None:
                    continue
                events.append(
                    WeatherEvent(
                        event_ts=w.date.timestamp(),
                        track_temp=w.track_temperature,
                        air_temp=w.air_temperature,
                        rainfall=w.rainfall,
                        wind_speed=w.wind_speed,
                    )
                )

    events.sort(key=lambda e: (e.event_ts, EVENT_KIND_ORDER[e.kind]))
    return events
