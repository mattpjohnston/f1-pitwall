"""Free Practice (FP1/FP2/FP3) leaderboard, long-run pace, and tyre wear model.

Ingests cached OpenF1 practice JSON files (practice_laps.json, practice_stints.json,
practice_meta.json, drivers.json) to produce a typed PracticeIntelligenceBundle for
both live/replay practice timing and Friday night race-pace projections.
"""

from __future__ import annotations

import json
import statistics
from pathlib import Path

import numpy as np
from pydantic import BaseModel, ConfigDict

from f1_core.ingest.schemas import (
    load_drivers_json,
    load_laps_json,
    load_practice_meta_json,
    load_stints_json,
)

FEATURED_PRACTICE_DIRS: dict[str, tuple[str, int, str]] = {
    "2025_sakhir": ("2025_10014_Sakhir", 2025, "Sakhir"),
    "2025_silverstone": ("2025_9947_Silverstone", 2025, "Silverstone"),
    "2026_madring": ("2026_11369_Madring", 2026, "Madring"),
    "2026_mexico_city": ("2026_11404_Mexico_City", 2026, "Mexico City"),
}


class PracticeStandingRow(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    position: int
    driver_number: int
    driver_code: str
    team_name: str
    best_lap_s: float
    gap_to_best_s: float
    best_compound: str
    laps_completed: int
    best_s1_s: float | None = None
    best_s2_s: float | None = None
    best_s3_s: float | None = None
    top_speed_kph: float | None = None
    long_run_pace_s: float | None = None
    long_run_compound: str | None = None
    long_run_deg_s_per_lap: float | None = None


class PracticeLongRunStint(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    driver_number: int
    driver_code: str
    team_name: str
    compound: str
    stint_laps: int
    mean_lap_s: float
    deg_slope_s_per_lap: float
    fuel_adj_pace_s: float


class PracticeCompoundSummary(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    compound: str
    n_long_stints: int
    median_long_run_pace_s: float
    median_deg_s_per_lap: float


class PracticeTimelineFrame(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    elapsed_min: int
    active_cars: int
    leader_code: str
    leader_lap_s: float
    standings: list[PracticeStandingRow]


class PracticeIntelligenceBundle(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    slug: str
    session_key: int
    session_name: str
    year: int
    circuit: str
    duration_min: int
    standings: list[PracticeStandingRow]
    long_runs: list[PracticeLongRunStint]
    compound_summary: list[PracticeCompoundSummary]
    timeline: list[PracticeTimelineFrame]


def _fit_ols_slope(xs: list[float], ys: list[float]) -> float:
    if len(xs) < 3:
        return 0.0
    x_arr = np.asarray(xs, dtype=np.float64)
    y_arr = np.asarray(ys, dtype=np.float64)
    x_mean = float(x_arr.mean())
    y_mean = float(y_arr.mean())
    denom = float(np.sum((x_arr - x_mean) ** 2))
    if denom < 1e-9:
        return 0.0
    slope = float(np.sum((x_arr - x_mean) * (y_arr - y_mean)) / denom)
    return max(-0.08, min(0.35, slope))


def build_practice_bundle(
    slug: str,
    *,
    data_dir: Path,
) -> PracticeIntelligenceBundle:
    if slug not in FEATURED_PRACTICE_DIRS:
        raise FileNotFoundError(f"Unknown practice slug: {slug}")
    folder_name, year, circuit = FEATURED_PRACTICE_DIRS[slug]
    race_dir = data_dir / folder_name
    return build_practice_bundle_from_dir(race_dir, slug=slug, year=year, circuit=circuit)


def build_practice_bundle_from_dir(
    race_dir: Path,
    *,
    slug: str,
    year: int,
    circuit: str,
    session_key: int = 0,
) -> PracticeIntelligenceBundle:
    meta_p = race_dir / "practice_meta.json"
    if meta_p.exists():
        meta = load_practice_meta_json(meta_p)
        p_sk = meta.session_key
        p_name = meta.session_name
    else:
        p_sk = max(session_key, 1)
        p_name = "Practice 2"
    laps = load_laps_json(race_dir / "practice_laps.json")
    stints = load_stints_json(race_dir / "practice_stints.json")
    drivers = load_drivers_json(race_dir / "drivers.json")

    drv_map: dict[int, tuple[str, str]] = {}
    for d in drivers:
        drv_map[d.driver_number] = (d.name_acronym or f"D{d.driver_number}", d.team_name or "Team")

    stints_by_drv: dict[int, list[tuple[int, int, str]]] = {}
    for st in stints:
        stints_by_drv.setdefault(st.driver_number, []).append(
            (st.lap_start or 1, st.stint_number, (st.compound or "MEDIUM").upper())
        )
    for drv_stints in stints_by_drv.values():
        drv_stints.sort(key=lambda item: (item[0], item[1]))

    def _lookup_stint(dn: int, lap_num: int) -> tuple[int, str]:
        rows = stints_by_drv.get(dn)
        if rows is None or len(rows) == 0:
            return 1, "MEDIUM"
        active_stint, active_comp = rows[0][1], rows[0][2]
        for lap_start, stint_num, comp in rows:
            if lap_start <= lap_num:
                active_stint, active_comp = stint_num, comp
            else:
                break
        return active_stint, active_comp

    valid_laps = [
        lp for lp in laps if lp.lap_duration is not None and 50.0 <= lp.lap_duration <= 165.0
    ]
    if not valid_laps:
        raise ValueError(f"No valid practice laps found for {slug}")

    overall_best = min(lp.lap_duration for lp in valid_laps if lp.lap_duration is not None)
    start_ts_vals = [lp.date_start.timestamp() for lp in valid_laps if lp.date_start is not None]
    t0 = min(start_ts_vals) if start_ts_vals else 0.0
    t_end = max(start_ts_vals) if start_ts_vals else 3600.0
    duration_min = max(45, min(65, round((t_end - t0) / 60.0) + 2))

    # Identify long runs (>= 5 consecutive green laps within 109% of overall best on same stint)
    laps_by_drv_stint: dict[tuple[int, int, str], list[tuple[int, float]]] = {}
    for lp in valid_laps:
        if lp.is_pit_out_lap or lp.lap_duration is None:
            continue
        if lp.lap_duration > overall_best * 1.11:
            continue
        stint_num, comp = _lookup_stint(lp.driver_number, lp.lap_number)
        laps_by_drv_stint.setdefault((lp.driver_number, stint_num, comp), []).append(
            (lp.lap_number, lp.lap_duration)
        )

    long_runs: list[PracticeLongRunStint] = []
    best_long_run_by_drv: dict[int, PracticeLongRunStint] = {}
    for (dn, _stint_num, comp), rows in laps_by_drv_stint.items():
        rows.sort(key=lambda r: r[0])
        if len(rows) < 5:
            continue
        durs = [d for _, d in rows]
        med = statistics.median(durs)
        clean = [(i, d) for i, (_, d) in enumerate(rows) if abs(d - med) <= 2.2]
        if len(clean) < 5:
            continue
        xs = [float(i) for i, _ in clean]
        # Add +0.06 s/lap fuel-burn compensation so wear slope reflects true tyre degradation
        ys_raw = [d for _, d in clean]
        ys_fuel_adj = [d + 0.06 * i for i, d in clean]
        slope = _fit_ols_slope(xs, ys_fuel_adj)
        mean_raw = float(statistics.mean(ys_raw))
        code, team = drv_map.get(dn, (f"D{dn}", "Team"))
        stint_obj = PracticeLongRunStint(
            driver_number=dn,
            driver_code=code,
            team_name=team,
            compound=comp,
            stint_laps=len(clean),
            mean_lap_s=round(mean_raw, 3),
            deg_slope_s_per_lap=round(slope, 4),
            fuel_adj_pace_s=round(mean_raw - 0.03 * len(clean), 3),
        )
        long_runs.append(stint_obj)
        prev = best_long_run_by_drv.get(dn)
        if prev is None or stint_obj.stint_laps > prev.stint_laps:
            best_long_run_by_drv[dn] = stint_obj

    long_runs.sort(key=lambda r: r.fuel_adj_pace_s)

    by_comp: dict[str, list[PracticeLongRunStint]] = {}
    for lr in long_runs:
        by_comp.setdefault(lr.compound, []).append(lr)
    compound_summary: list[PracticeCompoundSummary] = []
    for comp in ("SOFT", "MEDIUM", "HARD"):
        items = by_comp.get(comp, [])
        if not items:
            continue
        compound_summary.append(
            PracticeCompoundSummary(
                compound=comp,
                n_long_stints=len(items),
                median_long_run_pace_s=round(statistics.median(r.mean_lap_s for r in items), 3),
                median_deg_s_per_lap=round(
                    statistics.median(r.deg_slope_s_per_lap for r in items), 4
                ),
            )
        )

    def _standings_up_to(cutoff_ts: float | None) -> list[PracticeStandingRow]:
        subset = [
            lp
            for lp in valid_laps
            if cutoff_ts is None
            or lp.date_start is None
            or (lp.date_start.timestamp() + (lp.lap_duration or 0.0)) <= cutoff_ts
        ]
        per_drv: dict[
            int, list[tuple[float, str, float | None, float | None, float | None, float | None]]
        ] = {}
        lap_counts: dict[int, int] = {}
        for lp in laps:
            if (
                cutoff_ts is not None
                and lp.date_start is not None
                and lp.date_start.timestamp() > cutoff_ts
            ):
                continue
            lap_counts[lp.driver_number] = lap_counts.get(lp.driver_number, 0) + 1
        for lp in subset:
            if lp.lap_duration is None:
                continue
            _, comp = _lookup_stint(lp.driver_number, lp.lap_number)
            per_drv.setdefault(lp.driver_number, []).append(
                (
                    lp.lap_duration,
                    comp,
                    lp.duration_sector_1,
                    lp.duration_sector_2,
                    lp.duration_sector_3,
                    lp.st_speed,
                )
            )
        raw_rows: list[tuple[float, PracticeStandingRow]] = []
        for dn, entries in per_drv.items():
            best_entry = min(entries, key=lambda e: e[0])
            best_s1 = min((e[2] for e in entries if e[2] is not None), default=None)
            best_s2 = min((e[3] for e in entries if e[3] is not None), default=None)
            best_s3 = min((e[4] for e in entries if e[4] is not None), default=None)
            top_spd = max((e[5] for e in entries if e[5] is not None), default=None)
            code, team = drv_map.get(dn, (f"D{dn}", "Team"))
            lr = best_long_run_by_drv.get(dn) if cutoff_ts is None else None
            raw_rows.append(
                (
                    best_entry[0],
                    PracticeStandingRow(
                        position=1,
                        driver_number=dn,
                        driver_code=code,
                        team_name=team,
                        best_lap_s=round(best_entry[0], 3),
                        gap_to_best_s=0.0,
                        best_compound=best_entry[1],
                        laps_completed=lap_counts.get(dn, len(entries)),
                        best_s1_s=round(best_s1, 3) if best_s1 is not None else None,
                        best_s2_s=round(best_s2, 3) if best_s2 is not None else None,
                        best_s3_s=round(best_s3, 3) if best_s3 is not None else None,
                        top_speed_kph=round(top_spd, 1) if top_spd is not None else None,
                        long_run_pace_s=lr.mean_lap_s if lr is not None else None,
                        long_run_compound=lr.compound if lr is not None else None,
                        long_run_deg_s_per_lap=lr.deg_slope_s_per_lap if lr is not None else None,
                    ),
                )
            )
        raw_rows.sort(key=lambda pair: pair[0])
        if not raw_rows:
            return []
        leader_t = raw_rows[0][0]
        return [
            row.model_copy(
                update={"position": idx + 1, "gap_to_best_s": round(lap_t - leader_t, 3)}
            )
            for idx, (lap_t, row) in enumerate(raw_rows)
        ]

    final_standings = _standings_up_to(None)
    timeline: list[PracticeTimelineFrame] = []
    for elapsed in range(5, duration_min + 1, 5):
        cutoff = t0 + elapsed * 60.0
        st_rows = _standings_up_to(cutoff)
        if not st_rows:
            continue
        timeline.append(
            PracticeTimelineFrame(
                elapsed_min=elapsed,
                active_cars=len(st_rows),
                leader_code=st_rows[0].driver_code,
                leader_lap_s=st_rows[0].best_lap_s,
                standings=st_rows,
            )
        )
    if final_standings and (not timeline or timeline[-1].elapsed_min < duration_min):
        timeline.append(
            PracticeTimelineFrame(
                elapsed_min=duration_min,
                active_cars=len(final_standings),
                leader_code=final_standings[0].driver_code,
                leader_lap_s=final_standings[0].best_lap_s,
                standings=final_standings,
            )
        )

    return PracticeIntelligenceBundle(
        slug=slug,
        session_key=p_sk,
        session_name=p_name,
        year=year,
        circuit=circuit,
        duration_min=duration_min,
        standings=final_standings,
        long_runs=long_runs[:18],
        compound_summary=compound_summary,
        timeline=timeline,
    )


def export_all_practice_bundles(*, data_dir: Path, out_dir: Path) -> list[Path]:
    out_dir.mkdir(parents=True, exist_ok=True)
    written: list[Path] = []
    for slug in FEATURED_PRACTICE_DIRS:
        bundle = build_practice_bundle(slug, data_dir=data_dir)
        dest = out_dir / f"practice_{slug}.json"
        dest.write_text(
            json.dumps(bundle.model_dump(mode="json"), separators=(",", ":")),
            encoding="utf-8",
        )
        written.append(dest)
    return written
