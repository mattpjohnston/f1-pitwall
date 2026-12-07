"""2018-2022 full lap-by-lap historical race ingester via local TracingInsights-Archive cache.

Converts shallow sparse checkouts under `data/tracinginsights_raw/{2018..2022}` into strict
OpenF1-compatible race directories under `data/historical_races/` (exclusively `year <= 2022`,
never touching 2025 or 2026 sealed holdouts) so `f1_core.ingest.loader.load_race` loads all
2018-2022 Grands Prix identically to 2023-2024 OpenF1 races.
"""

from __future__ import annotations

import argparse
import json
import math
import statistics
import sys
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from f1_core.core.types import WET_COMPOUNDS
from f1_core.ingest.fastf1_backfill import DEFAULT_HIST_DIR, load_historical_results
from f1_core.ingest.loader import load_race
from f1_core.ingest.manifest import discover_cached_races

DEFAULT_TI_RAW_DIR = Path(__file__).resolve().parents[3] / "data" / "tracinginsights_raw"
DEFAULT_HIST_RACES_DIR = Path(__file__).resolve().parents[3] / "data" / "historical_races"

# Map TracingInsights event directory names -> canonical OpenF1 circuit short names.
EVENT_TO_CIRCUIT: dict[str, str] = {
    "70th Anniversary Grand Prix": "Silverstone",
    "Abu Dhabi Grand Prix": "Yas Marina Circuit",
    "Australian Grand Prix": "Melbourne",
    "Austrian Grand Prix": "Spielberg",
    "Azerbaijan Grand Prix": "Baku",
    "Bahrain Grand Prix": "Sakhir",
    "Belgian Grand Prix": "Spa-Francorchamps",
    "Brazilian Grand Prix": "Interlagos",
    "British Grand Prix": "Silverstone",
    "Canadian Grand Prix": "Montreal",
    "Chinese Grand Prix": "Shanghai",
    "Dutch Grand Prix": "Zandvoort",
    "Eifel Grand Prix": "Nurburgring",
    "Emilia Romagna Grand Prix": "Imola",
    "French Grand Prix": "Le Castellet",
    "German Grand Prix": "Hockenheim",
    "Hungarian Grand Prix": "Hungaroring",
    "Italian Grand Prix": "Monza",
    "Japanese Grand Prix": "Suzuka",
    "Mexican Grand Prix": "Mexico City",
    "Mexico City Grand Prix": "Mexico City",
    "Miami Grand Prix": "Miami",
    "Monaco Grand Prix": "Monte Carlo",
    "Portuguese Grand Prix": "Portimao",
    "Qatar Grand Prix": "Lusail",
    "Russian Grand Prix": "Sochi",
    "Sakhir Grand Prix": "Sakhir",
    "Saudi Arabian Grand Prix": "Jeddah",
    "Singapore Grand Prix": "Singapore",
    "Spanish Grand Prix": "Catalunya",
    "Styrian Grand Prix": "Spielberg",
    "São Paulo Grand Prix": "Interlagos",
    "Turkish Grand Prix": "Istanbul",
    "Tuscan Grand Prix": "Mugello",
    "United States Grand Prix": "Austin",
}

# 2018 Pirelli rainbow compounds ordered from softest -> hardest.
_RAINBOW_SOFTNESS_ORDER: list[str] = [
    "HYPERSOFT",
    "ULTRASOFT",
    "SUPERSOFT",
    "SOFT",
    "MEDIUM",
    "HARD",
    "SUPERHARD",
]


def _is_none_like(val: Any) -> bool:  # noqa: ANN401
    return val is None or (
        isinstance(val, str) and val.strip().lower() in ("", "none", "nan", "nat")
    )


def _as_float(val: Any) -> float | None:  # noqa: ANN401
    if _is_none_like(val):
        return None
    try:
        f = float(val)
        return f if math.isfinite(f) else None
    except (TypeError, ValueError):
        return None


def _as_int(val: Any) -> int | None:  # noqa: ANN401
    if _is_none_like(val):
        return None
    try:
        return round(float(val))
    except (TypeError, ValueError):
        return None


def _parse_iso_utc_ts(raw: Any) -> float | None:  # noqa: ANN401
    if _is_none_like(raw) or not isinstance(raw, str):
        return None
    s = raw.strip()
    if s.endswith("Z"):
        s = s[:-1]
    if "+" in s:
        s = s.split("+", maxsplit=1)[0]
    if "." in s:
        head, frac = s.split(".", maxsplit=1)
        s = f"{head}.{frac[:6].ljust(6, '0')}"
    try:
        dt = datetime.fromisoformat(s).replace(tzinfo=UTC)
        return dt.timestamp()
    except ValueError:
        return None


def _fmt_iso_utc(ts: float) -> str:
    return datetime.fromtimestamp(ts, tz=UTC).isoformat()


def build_weekend_compound_map(raw_compounds: set[str]) -> dict[str, str]:
    """Normalize 2018 rainbow & 2019-2022 Pirelli dry names into SOFT/MEDIUM/HARD."""
    upper = {c.strip().upper() for c in raw_compounds if c and c.strip().upper() != "UNKNOWN"}
    out: dict[str, str] = {"INTERMEDIATE": "INTERMEDIATE", "WET": "WET", "UNKNOWN": "UNKNOWN"}
    dry_present = [c for c in _RAINBOW_SOFTNESS_ORDER if c in upper]
    if not dry_present:
        return out
    if set(dry_present).issubset({"SOFT", "MEDIUM", "HARD"}):
        for c in dry_present:
            out[c] = c
        return out
    # Rank ordered 2018 dry compounds into SOFT (softest), MEDIUM (mid), HARD (hardest).
    out[dry_present[0]] = "SOFT"
    out[dry_present[-1]] = "HARD"
    for c in dry_present[1:-1]:
        out[c] = "MEDIUM"
    if len(dry_present) == 2:
        out[dry_present[1]] = "HARD"
    elif len(dry_present) == 1:
        out[dry_present[0]] = "MEDIUM"
    return out


def _estimate_session_t0(driver_blobs: list[dict[str, Any]], fallback_date: str) -> float:
    anchors: list[float] = []
    for blob in driver_blobs:
        lsds = blob.get("lSD") or []
        lsts = blob.get("lST") or []
        for raw_dt, raw_st in zip(lsds, lsts, strict=False):
            ts = _parse_iso_utc_ts(raw_dt)
            st = _as_float(raw_st)
            if ts is not None and st is not None:
                anchors.append(ts - st)
    if anchors:
        return float(statistics.median(anchors))
    try:
        base_dt = datetime.fromisoformat(f"{fallback_date}T13:00:00+00:00")
        return base_dt.timestamp()
    except ValueError:
        return datetime(2020, 1, 1, 13, 0, tzinfo=UTC).timestamp()


def _blob_driver_number(blob: dict[str, Any]) -> int | None:
    raw = blob.get("dNum")
    if isinstance(raw, list):
        for item in raw:
            dn = _as_int(item)
            if dn is not None and 1 <= dn <= 99:
                return dn
        return None
    dn = _as_int(raw)
    return dn if (dn is not None and 1 <= dn <= 99) else None


def _blob_first_str(blob: dict[str, Any], key: str, default: str) -> str:
    raw = blob.get(key)
    if isinstance(raw, list):
        for item in raw:
            if not _is_none_like(item):
                s = str(item).strip()
                if s:
                    return s
        return default
    if not _is_none_like(raw):
        s = str(raw).strip()
        if s:
            return s
    return default


def _load_session_drivers(
    session_dir: Path,
    blobs: dict[str, dict[str, Any]],
) -> list[dict[str, Any]]:
    dp = session_dir / "drivers.json"
    tc_by_code: dict[str, str] = {}
    out: list[dict[str, Any]] = []
    seen: set[int] = set()
    if dp.is_file():
        raw = json.loads(dp.read_text(encoding="utf-8"))
        rows = raw.get("drivers", []) if isinstance(raw, dict) else []
        for row in rows:
            if not isinstance(row, dict):
                continue
            code_k = str(row.get("driver") or "").strip().upper()[:8]
            if code_k and row.get("tc"):
                tc_by_code[code_k] = str(row.get("tc"))
            dn = _as_int(row.get("dn"))
            if dn is None or not (1 <= dn <= 99) or dn in seen:
                continue
            seen.add(dn)
            code = code_k or str(dn)
            team = str(row.get("team") or "Unknown").strip() or "Unknown"
            out.append(
                {
                    "driver_number": dn,
                    "name_acronym": code,
                    "team_name": team,
                    "team_colour": str(row.get("tc") or ""),
                }
            )
    # Fill any drivers missing from drivers.json (e.g. 2018-2019 where dn wasn't emitted there)
    for folder_code, blob in sorted(blobs.items()):
        dn = _blob_driver_number(blob)
        if dn is None or dn in seen:
            continue
        seen.add(dn)
        code = _blob_first_str(blob, "drv", folder_code).upper()[:8]
        team = _blob_first_str(blob, "team", "Unknown")
        out.append(
            {
                "driver_number": dn,
                "name_acronym": code,
                "team_name": team,
                "team_colour": tc_by_code.get(code, ""),
            }
        )
    return out


def _load_driver_laptimes(
    session_dir: Path,
) -> dict[str, dict[str, Any]]:
    blobs: dict[str, dict[str, Any]] = {}
    for drv_dir in sorted(session_dir.iterdir()):
        if not drv_dir.is_dir():
            continue
        lp = drv_dir / "laptimes.json"
        if not lp.is_file():
            continue
        blobs[drv_dir.name] = json.loads(lp.read_text(encoding="utf-8"))
    return blobs


def _convert_session_laps_and_stints(
    blobs: dict[str, dict[str, Any]],
    t0_epoch: float,
    comp_map: dict[str, str],
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    laps_out: list[dict[str, Any]] = []
    stints_out: list[dict[str, Any]] = []

    for blob in blobs.values():
        dn = _blob_driver_number(blob)
        if dn is None:
            continue
        n = len(blob.get("lap") or [])
        lap_arr = blob.get("lap") or []
        time_arr = blob.get("time") or []
        s1_arr = blob.get("s1") or []
        s2_arr = blob.get("s2") or []
        s3_arr = blob.get("s3") or []
        stint_arr = blob.get("stint") or []
        comp_arr = blob.get("compound") or []
        life_arr = blob.get("life") or []
        lsd_arr = blob.get("lSD") or []
        lst_arr = blob.get("lST") or []
        sest_arr = blob.get("sesT") or []
        pout_arr = blob.get("pout") or []
        vst_arr = blob.get("vst") or []
        vi1_arr = blob.get("vi1") or []
        vi2_arr = blob.get("vi2") or []

        stint_meta: dict[int, tuple[int, str, int]] = {}
        cur_stint = 1
        cur_comp = "MEDIUM"
        for i in range(n):
            ln = _as_int(lap_arr[i] if i < len(lap_arr) else None)
            if ln is None or ln < 1:
                continue
            dur = _as_float(time_arr[i] if i < len(time_arr) else None)
            if dur is not None and dur <= 0.0:
                dur = None
            st_raw = _as_int(stint_arr[i] if i < len(stint_arr) else None)
            if st_raw is not None and st_raw >= 1:
                cur_stint = st_raw
            raw_c = comp_arr[i] if i < len(comp_arr) else None
            if not _is_none_like(raw_c):
                c_up = str(raw_c).strip().upper()
                cur_comp = comp_map.get(c_up, c_up if c_up in WET_COMPOUNDS else "UNKNOWN")
            life_v = _as_int(life_arr[i] if i < len(life_arr) else None)
            if cur_stint not in stint_meta:
                age_start = max(0, (life_v - 1)) if (life_v is not None and life_v >= 1) else 0
                stint_meta[cur_stint] = (ln, cur_comp, age_start)
            elif stint_meta[cur_stint][1] == "UNKNOWN" and cur_comp != "UNKNOWN":
                stint_meta[cur_stint] = (
                    stint_meta[cur_stint][0],
                    cur_comp,
                    stint_meta[cur_stint][2],
                )

            start_ts = _parse_iso_utc_ts(lsd_arr[i] if i < len(lsd_arr) else None)
            if start_ts is None:
                lst_v = _as_float(lst_arr[i] if i < len(lst_arr) else None)
                sest_v = _as_float(sest_arr[i] if i < len(sest_arr) else None)
                if lst_v is not None:
                    start_ts = t0_epoch + lst_v
                elif sest_v is not None and dur is not None:
                    start_ts = t0_epoch + (sest_v - dur)
            if start_ts is None or dur is None:
                continue

            is_pout = _as_float(pout_arr[i] if i < len(pout_arr) else None) is not None
            s1 = _as_float(s1_arr[i] if i < len(s1_arr) else None)
            s2 = _as_float(s2_arr[i] if i < len(s2_arr) else None)
            s3 = _as_float(s3_arr[i] if i < len(s3_arr) else None)
            laps_out.append(
                {
                    "driver_number": dn,
                    "lap_number": ln,
                    "date_start": _fmt_iso_utc(start_ts),
                    "lap_duration": round(dur, 4),
                    "duration_sector_1": round(s1, 4) if (s1 is not None and s1 > 0.0) else None,
                    "duration_sector_2": round(s2, 4) if (s2 is not None and s2 > 0.0) else None,
                    "duration_sector_3": round(s3, 4) if (s3 is not None and s3 > 0.0) else None,
                    "i1_speed": _as_float(vi1_arr[i] if i < len(vi1_arr) else None),
                    "i2_speed": _as_float(vi2_arr[i] if i < len(vi2_arr) else None),
                    "st_speed": _as_float(vst_arr[i] if i < len(vst_arr) else None),
                    "is_pit_out_lap": is_pout,
                }
            )

        for s_num in sorted(stint_meta):
            l_start, s_comp, age0 = stint_meta[s_num]
            stints_out.append(
                {
                    "driver_number": dn,
                    "stint_number": s_num,
                    "lap_start": l_start,
                    "compound": s_comp,
                    "tyre_age_at_start": age0,
                }
            )

    return laps_out, stints_out


def _extract_race_control(
    race_dir: Path,
    blobs: dict[str, dict[str, Any]],
    t0_epoch: float,
) -> list[dict[str, Any]]:
    rc_out: list[dict[str, Any]] = []
    rcm_path = race_dir / "rcm.json"
    if rcm_path.is_file():
        rcm = json.loads(rcm_path.read_text(encoding="utf-8"))
        times = rcm.get("time") or []
        msgs = rcm.get("msg") or []
        flags = rcm.get("flag") or []
        cats = rcm.get("cat") or []
        laps = rcm.get("lap") or []
        for idx in range(min(len(times), len(msgs))):
            ts = _parse_iso_utc_ts(times[idx])
            if ts is None or _is_none_like(msgs[idx]):
                continue
            fl = flags[idx] if idx < len(flags) and not _is_none_like(flags[idx]) else None
            ct = cats[idx] if idx < len(cats) and not _is_none_like(cats[idx]) else None
            ln = _as_int(laps[idx] if idx < len(laps) else None)
            rc_out.append(
                {
                    "date": _fmt_iso_utc(ts),
                    "lap_number": ln if (ln is not None and ln >= 0) else None,
                    "category": str(ct) if ct is not None else None,
                    "flag": str(fl) if fl is not None else None,
                    "message": str(msgs[idx]),
                }
            )

    # Always supplement (especially 2018-2021 without rcm.json) using FastF1 lap track status!
    has_sc_vsc_rcm = any(
        "SAFETY CAR DEPLOYED" in str(r.get("message", "")).upper()
        or "RED FLAG" in str(r.get("message", "")).upper()
        for r in rc_out
    )
    if not has_sc_vsc_rcm:
        # Take leader track status transitions by lap finish time
        by_lap: dict[int, tuple[float, str]] = {}
        for blob in blobs.values():
            laps = blob.get("lap") or []
            statuses = blob.get("status") or []
            sests = blob.get("sesT") or []
            for ln_r, st_r, ses_r in zip(laps, statuses, sests, strict=False):
                ln = _as_int(ln_r)
                ses = _as_float(ses_r)
                if ln is None or ses is None or _is_none_like(st_r):
                    continue
                prev = by_lap.get(ln)
                if prev is None or ses < prev[0]:
                    by_lap[ln] = (ses, str(st_r))
        cur_state = "GREEN"
        for ln in sorted(by_lap):
            ses, st_str = by_lap[ln]
            ts_str = _fmt_iso_utc(t0_epoch + ses - 30.0)
            if "5" in st_str:
                next_state = "RED"
            elif "4" in st_str:
                next_state = "SC"
            elif "6" in st_str or "7" in st_str:
                next_state = "VSC"
            else:
                next_state = "GREEN"
            if next_state != cur_state:
                if next_state == "SC":
                    rc_out.append(
                        {
                            "date": ts_str,
                            "lap_number": ln,
                            "category": "SafetyCar",
                            "flag": None,
                            "message": "SAFETY CAR DEPLOYED",
                        }
                    )
                elif next_state == "VSC":
                    rc_out.append(
                        {
                            "date": ts_str,
                            "lap_number": ln,
                            "category": "SafetyCar",
                            "flag": None,
                            "message": "VIRTUAL SAFETY CAR DEPLOYED",
                        }
                    )
                elif next_state == "RED":
                    rc_out.append(
                        {
                            "date": ts_str,
                            "lap_number": ln,
                            "category": "Flag",
                            "flag": "RED",
                            "message": "RED FLAG",
                        }
                    )
                elif cur_state in ("SC", "VSC", "RED"):
                    msg = (
                        "GREEN LIGHT - PIT EXIT OPEN"
                        if cur_state == "RED"
                        else ("VIRTUAL SAFETY CAR ENDING" if cur_state == "VSC" else "TRACK CLEAR")
                    )
                    rc_out.append(
                        {
                            "date": _fmt_iso_utc(t0_epoch + ses),
                            "lap_number": ln,
                            "category": "Flag",
                            "flag": "GREEN",
                            "message": msg,
                        }
                    )
                cur_state = next_state

    rc_out.sort(key=lambda r: str(r.get("date") or ""))
    return rc_out


def _extract_weather(
    race_dir: Path,
    blobs: dict[str, dict[str, Any]],
    t0_epoch: float,
) -> list[dict[str, Any]]:
    wp = race_dir / "weather.json"
    out: list[dict[str, Any]] = []
    if wp.is_file():
        w = json.loads(wp.read_text(encoding="utf-8"))
        wt = w.get("wT") or []
        wat = w.get("wAT") or []
        wtt = w.get("wTT") or []
        wr = w.get("wR") or []
        wh = w.get("wH") or []
        wws = w.get("wWS") or []
        for idx, t_rel in enumerate(wt):
            tf = _as_float(t_rel)
            if tf is None:
                continue
            rain_v = wr[idx] if idx < len(wr) else False
            tt = _as_float(wtt[idx] if idx < len(wtt) else None)
            at = _as_float(wat[idx] if idx < len(wat) else None)
            hum = _as_float(wh[idx] if idx < len(wh) else None)
            ws = _as_float(wws[idx] if idx < len(wws) else None)
            out.append(
                {
                    "date": _fmt_iso_utc(t0_epoch + tf),
                    "track_temperature": float(
                        max(-20.0, min(90.0, tt if tt is not None else 30.0))
                    ),
                    "air_temperature": float(max(-20.0, min(70.0, at if at is not None else 22.0))),
                    "humidity": float(hum) if hum is not None else 50.0,
                    "rainfall": 1 if bool(rain_v) else 0,
                    "wind_speed": float(max(0.0, ws if ws is not None else 0.0)),
                }
            )
    if not out:
        # Reconstruct per-lap weather from first driver blob if weather.json is absent.
        seen_t: set[int] = set()
        for blob in blobs.values():
            sests = blob.get("sesT") or []
            wtt = blob.get("wTT") or []
            wat = blob.get("wAT") or []
            wr = blob.get("wR") or []
            wh = blob.get("wH") or []
            wws = blob.get("wWS") or []
            for idx, ses_r in enumerate(sests):
                ses = _as_float(ses_r)
                if ses is None:
                    continue
                bucket = int(ses // 60.0)
                if bucket in seen_t:
                    continue
                seen_t.add(bucket)
                tt = _as_float(wtt[idx] if idx < len(wtt) else None)
                at = _as_float(wat[idx] if idx < len(wat) else None)
                hum = _as_float(wh[idx] if idx < len(wh) else None)
                ws = _as_float(wws[idx] if idx < len(wws) else None)
                rain_v = wr[idx] if idx < len(wr) else False
                out.append(
                    {
                        "date": _fmt_iso_utc(t0_epoch + ses),
                        "track_temperature": float(
                            max(-20.0, min(90.0, tt if tt is not None else 30.0))
                        ),
                        "air_temperature": float(
                            max(-20.0, min(70.0, at if at is not None else 22.0))
                        ),
                        "humidity": float(hum) if hum is not None else 50.0,
                        "rainfall": 1 if bool(rain_v) else 0,
                        "wind_speed": float(max(0.0, ws if ws is not None else 0.0)),
                    }
                )
        out.sort(key=lambda r: str(r["date"]))
    return out


def _extract_pits(
    blobs: dict[str, dict[str, Any]],
    t0_epoch: float,
) -> list[dict[str, Any]]:
    pits_out: list[dict[str, Any]] = []
    seen: set[tuple[int, int]] = set()
    for blob in blobs.values():
        dn = _blob_driver_number(blob)
        if dn is None:
            continue
        laps = blob.get("lap") or []
        pins = blob.get("pin") or []
        pouts = blob.get("pout") or []
        sests = blob.get("sesT") or []
        stints = blob.get("stint") or []
        for idx, ln_r in enumerate(laps):
            ln = _as_int(ln_r)
            if ln is None or ln < 1:
                continue
            pin_t = _as_float(pins[idx] if idx < len(pins) else None)
            next_stint = _as_int(stints[idx + 1] if idx + 1 < len(stints) else None)
            cur_stint = _as_int(stints[idx] if idx < len(stints) else None)
            next_pout = _as_float(pouts[idx + 1] if idx + 1 < len(pouts) else None)
            is_stint_end = (
                cur_stint is not None and next_stint is not None and next_stint > cur_stint
            )
            if pin_t is None and not (is_stint_end or next_pout is not None):
                continue
            if (dn, ln) in seen:
                continue
            seen.add((dn, ln))
            ses_v = _as_float(sests[idx] if idx < len(sests) else None)
            pit_rel = pin_t if pin_t is not None else ses_v
            if pit_rel is None:
                continue
            lane = 22.0
            if pin_t is not None and next_pout is not None and 12.0 <= (next_pout - pin_t) <= 48.0:
                lane = float(next_pout - pin_t)
            pits_out.append(
                {
                    "driver_number": dn,
                    "lap_number": ln,
                    "date": _fmt_iso_utc(t0_epoch + pit_rel),
                    "lane_duration": round(lane, 3),
                    "pit_duration": round(lane, 3),
                    "stop_duration": None,
                }
            )
    pits_out.sort(key=lambda r: str(r["date"]))
    return pits_out


def backfill_tracinginsights_races(
    *,
    ti_raw_dir: Path = DEFAULT_TI_RAW_DIR,
    hist_fastf1_dir: Path = DEFAULT_HIST_DIR,
    out_dir: Path = DEFAULT_HIST_RACES_DIR,
) -> dict[str, Any]:
    """Convert 2018-2022 TracingInsights events into validated OpenF1-compatible race dirs."""
    hist_summaries = [h for h in load_historical_results(hist_fastf1_dir) if h.year <= 2022]
    hist_by_yc: dict[tuple[int, str], list[Any]] = {}
    for h in hist_summaries:
        hist_by_yc.setdefault((h.year, h.circuit), []).append(h)

    converted = 0
    skipped: list[str] = []
    by_year: dict[int, int] = {}

    for year in range(2018, 2023):
        year_dir = ti_raw_dir / str(year)
        if not year_dir.is_dir():
            continue
        for ev_dir in sorted(year_dir.iterdir()):
            if not ev_dir.is_dir() or ev_dir.name.startswith("."):
                continue
            race_sub = ev_dir / "Race"
            if not race_sub.is_dir():
                continue
            circuit = EVENT_TO_CIRCUIT.get(ev_dir.name)
            if circuit is None:
                skipped.append(f"{year}/{ev_dir.name}: unmapped circuit")
                continue
            blobs = _load_driver_laptimes(race_sub)
            drivers = _load_session_drivers(race_sub, blobs)
            if len(blobs) < 8 or len(drivers) < 8:
                skipped.append(f"{year}/{ev_dir.name}: too few drivers ({len(blobs)})")
                continue

            # Identify exact round/date from historical_fastf1 using anchor date first.
            approx_date = ""
            for b in blobs.values():
                for dt_s in b.get("lSD") or []:
                    if isinstance(dt_s, str) and len(dt_s) >= 10 and dt_s[0].isdigit():
                        approx_date = dt_s[:10]
                        break
                if approx_date:
                    break
            cands = hist_by_yc.get((year, circuit), [])
            matched = None
            if len(cands) == 1:
                matched = cands[0]
            elif len(cands) > 1 and approx_date:
                matched = min(
                    cands,
                    key=lambda h: abs(
                        datetime.fromisoformat(h.date).toordinal()
                        - datetime.fromisoformat(approx_date).toordinal()
                    ),
                )
            elif cands:
                matched = cands[0]

            if matched is None:
                skipped.append(f"{year}/{ev_dir.name}: no historical_fastf1 match")
                continue

            # Extra safety guard: strictly <= 2022 only.
            if matched.year >= 2025:
                raise ValueError(f"Leakage guard violated: year={matched.year}")

            t0_epoch = _estimate_session_t0(list(blobs.values()), matched.date)
            raw_comps = {
                str(c).strip().upper()
                for b in blobs.values()
                for c in (b.get("compound") or [])
                if not _is_none_like(c)
            }
            comp_map = build_weekend_compound_map(raw_comps)
            laps_out, stints_out = _convert_session_laps_and_stints(blobs, t0_epoch, comp_map)
            pits_out = _extract_pits(blobs, t0_epoch)
            rc_out = _extract_race_control(race_sub, blobs, t0_epoch)
            wx_out = _extract_weather(race_sub, blobs, t0_epoch)

            r_dir = out_dir / f"{year}_{matched.session_key}_{circuit.replace(' ', '_')}"
            r_dir.mkdir(parents=True, exist_ok=True)
            (r_dir / "meta.json").write_text(
                json.dumps(
                    {
                        "session_key": matched.session_key,
                        "year": year,
                        "circuit": circuit,
                        "date": matched.date,
                        "split": "train_2024",
                        "notes": f"TracingInsights {year} {ev_dir.name}",
                    },
                    indent=2,
                ),
                encoding="utf-8",
            )
            (r_dir / "drivers.json").write_text(json.dumps(drivers), encoding="utf-8")
            (r_dir / "laps.json").write_text(json.dumps(laps_out), encoding="utf-8")
            (r_dir / "stints.json").write_text(json.dumps(stints_out), encoding="utf-8")
            (r_dir / "pit.json").write_text(json.dumps(pits_out), encoding="utf-8")
            (r_dir / "race_control.json").write_text(json.dumps(rc_out), encoding="utf-8")
            (r_dir / "weather.json").write_text(json.dumps(wx_out), encoding="utf-8")
            (r_dir / "results.json").write_text(
                json.dumps([r.model_dump() for r in matched.results], indent=2),
                encoding="utf-8",
            )
            grid_rows = [
                {
                    "driver_number": r.driver_number,
                    "position": r.grid_position if r.grid_position >= 1 else 20,
                    "lap_duration": None,
                }
                for r in matched.results
            ]
            (r_dir / "starting_grid.json").write_text(json.dumps(grid_rows), encoding="utf-8")
            if matched.quali_results:
                (r_dir / "quali_results.json").write_text(
                    json.dumps([q.model_dump() for q in matched.quali_results], indent=2),
                    encoding="utf-8",
                )

            # Convert Qualifying & Practice 2 if present
            for sub_name, prefix in (("Qualifying", "quali"), ("Practice 2", "fp2")):
                sub_dir = ev_dir / sub_name
                if not sub_dir.is_dir():
                    continue
                sub_blobs = _load_driver_laptimes(sub_dir)
                if not sub_blobs:
                    continue
                sub_t0 = _estimate_session_t0(list(sub_blobs.values()), matched.date)
                sub_comps = {
                    str(c).strip().upper()
                    for b in sub_blobs.values()
                    for c in (b.get("compound") or [])
                    if not _is_none_like(c)
                }
                sub_cmap = build_weekend_compound_map(sub_comps)
                s_laps, s_stints = _convert_session_laps_and_stints(sub_blobs, sub_t0, sub_cmap)
                (r_dir / f"{prefix}_laps.json").write_text(json.dumps(s_laps), encoding="utf-8")
                (r_dir / f"{prefix}_stints.json").write_text(json.dumps(s_stints), encoding="utf-8")
                if prefix == "fp2":
                    (r_dir / "practice_laps.json").write_text(json.dumps(s_laps), encoding="utf-8")
                    (r_dir / "practice_stints.json").write_text(
                        json.dumps(s_stints), encoding="utf-8"
                    )
                    (r_dir / "practice_meta.json").write_text(
                        json.dumps(
                            {
                                "session_key": matched.session_key,
                                "session_name": "Practice 2",
                            }
                        ),
                        encoding="utf-8",
                    )

            converted += 1
            by_year[year] = by_year.get(year, 0) + 1

    # Validate every converted race loads cleanly through OpenF1 loader.
    validated = 0
    removed: list[str] = []
    invalid: list[str] = []
    specs = discover_cached_races(out_dir, require_pits=False)
    for sp in specs:
        r_dir = out_dir / f"{sp.year}_{sp.session_key}_{sp.circuit.replace(' ', '_')}"
        try:
            rd = load_race(sp, out_dir)
            if len(rd.laps) >= 200 and rd.total_laps >= 10:
                validated += 1
            else:
                for p in r_dir.iterdir():
                    p.unlink(missing_ok=True)
                r_dir.rmdir()
                removed.append(f"{sp.year}_{sp.circuit}: too short (laps={len(rd.laps)})")
        except Exception as exc:
            invalid.append(f"{sp.year}_{sp.circuit}: {exc}")

    return {
        "converted": converted,
        "validated": validated,
        "removed": removed,
        "by_year": by_year,
        "skipped": skipped,
        "invalid": invalid,
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Backfill 2018-2022 lap-by-lap races from TracingInsights-Archive cache."
    )
    parser.add_argument("--ti-raw-dir", type=Path, default=DEFAULT_TI_RAW_DIR)
    parser.add_argument("--hist-fastf1-dir", type=Path, default=DEFAULT_HIST_DIR)
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_HIST_RACES_DIR)
    args = parser.parse_args(argv)
    summary = backfill_tracinginsights_races(
        ti_raw_dir=args.ti_raw_dir,
        hist_fastf1_dir=args.hist_fastf1_dir,
        out_dir=args.out_dir,
    )
    print(json.dumps(summary, indent=2), flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
