"""Historical 2018-2024 race results & qualifying backfill via unauthenticated Jolpica/Ergast.

Note: FastF1 3.10.0 live-timing static endpoints (`livetiming.formula1.com/static/`) now
require an authenticated Formula 1 account token (HTTP 401 without sign-in). When no local
FastF1 token is present, this module uses the public unauthenticated Jolpica/Ergast API
(`https://api.jolpi.ca/ergast/f1/`) with season-level pagination to backfill official FIA
classifications, grid positions, mechanical vs. accident DNF labels, and Q1/Q2/Q3 timings
for 2018-2024 (strictly <= 2024; 2025 & 2026 remain sealed holdouts).
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path
from typing import Any, Literal

import httpx
from pydantic import BaseModel, ConfigDict, Field, TypeAdapter

JOLPICA_BASE_URL = "https://api.jolpi.ca/ergast/f1"
DEFAULT_HIST_DIR = Path(__file__).resolve().parents[3] / "data" / "historical_fastf1"
DEFAULT_DATA_DIR = Path(__file__).resolve().parents[3] / "data"

DnfCategory = Literal["FINISHED", "MECHANICAL", "ACCIDENT", "OTHER"]

CIRCUIT_ID_MAP: dict[str, str] = {
    "albert_park": "Melbourne",
    "americas": "Austin",
    "bahrain": "Sakhir",
    "baku": "Baku",
    "catalunya": "Catalunya",
    "hockenheimring": "Hockenheim",
    "hungaroring": "Hungaroring",
    "imola": "Imola",
    "interlagos": "Interlagos",
    "istanbul": "Istanbul",
    "jeddah": "Jeddah",
    "losail": "Lusail",
    "marina_bay": "Singapore",
    "miami": "Miami",
    "monaco": "Monte Carlo",
    "monza": "Monza",
    "mugello": "Mugello",
    "nurburgring": "Nurburgring",
    "portimao": "Portimao",
    "red_bull_ring": "Spielberg",
    "ricard": "Le Castellet",
    "rodriguez": "Mexico City",
    "shanghai": "Shanghai",
    "silverstone": "Silverstone",
    "sochi": "Sochi",
    "spa": "Spa-Francorchamps",
    "suzuka": "Suzuka",
    "vegas": "Las Vegas",
    "villeneuve": "Montreal",
    "yas_marina": "Yas Marina Circuit",
    "zandvoort": "Zandvoort",
}

_ACCIDENT_KEYWORDS: tuple[str, ...] = (
    "accident",
    "collision",
    "crash",
    "spun off",
    "damage",
    "front wing",
    "rear wing",
    "debris",
    "puncture",
)

_MECHANICAL_KEYWORDS: tuple[str, ...] = (
    "engine",
    "gearbox",
    "hydraulics",
    "hydraulic",
    "power unit",
    "brake",
    "suspension",
    "electrical",
    "electronics",
    "overheating",
    "water",
    "oil",
    "fuel",
    "transmission",
    "differential",
    "exhaust",
    "turbo",
    "ers",
    "battery",
    "mgu",
    "cooling",
    "clutch",
    "throttle",
    "steering",
    "wheel",
    "tyre",
    "mechanical",
    "technical",
    "radiator",
    "drivetrain",
    "vibrations",
    "undertray",
    "floor",
    "spark plug",
    "driveshaft",
    "power loss",
    "fire",
    "pneumatics",
    "sensor",
)


class HistoricalDriverResult(BaseModel):
    model_config = ConfigDict(frozen=True, extra="ignore")

    driver_number: int = Field(ge=1)
    driver_code: str
    team_name: str
    constructor_id: str = ""
    grid_position: int = Field(ge=0)
    position: int = Field(ge=1)
    classified_position: str = ""
    laps_completed: int = Field(ge=0)
    points: float = Field(ge=0.0)
    status: str
    dnf_category: DnfCategory


class HistoricalQualiResult(BaseModel):
    model_config = ConfigDict(frozen=True, extra="ignore")

    driver_number: int = Field(ge=1)
    driver_code: str
    team_name: str
    position: int = Field(ge=1)
    q1_s: float | None = None
    q2_s: float | None = None
    q3_s: float | None = None
    best_lap_s: float | None = None
    gap_to_pole_s: float = 0.0


class HistoricalRaceSummary(BaseModel):
    model_config = ConfigDict(frozen=True, extra="ignore")

    session_key: int
    year: int
    round_number: int
    circuit: str
    date: str
    total_laps: int
    results: list[HistoricalDriverResult]
    quali_results: list[HistoricalQualiResult] = Field(default_factory=list)


_RESULTS_ADAPTER: TypeAdapter[list[HistoricalDriverResult]] = TypeAdapter(
    list[HistoricalDriverResult]
)
_QUALI_ADAPTER: TypeAdapter[list[HistoricalQualiResult]] = TypeAdapter(list[HistoricalQualiResult])


def classify_dnf_status(status: str) -> DnfCategory:
    s = status.strip().lower()
    if s in ("finished", "lapped") or s.startswith("+"):
        return "FINISHED"
    if any(kw in s for kw in _ACCIDENT_KEYWORDS):
        return "ACCIDENT"
    if any(kw in s for kw in _MECHANICAL_KEYWORDS):
        return "MECHANICAL"
    return "OTHER"


def parse_lap_time_str(raw: str | None) -> float | None:
    if raw is None:
        return None
    s = raw.strip()
    if not s:
        return None
    try:
        if ":" in s:
            mins, secs = s.split(":", maxsplit=1)
            return round(int(mins) * 60.0 + float(secs), 4)
        return round(float(s), 4)
    except ValueError:
        return None


def normalize_circuit_name(circuit_obj: dict[str, Any]) -> str:
    cid = str(circuit_obj.get("circuitId") or "").strip().lower()
    if cid in CIRCUIT_ID_MAP:
        return CIRCUIT_ID_MAP[cid]
    loc = circuit_obj.get("Location")
    if isinstance(loc, dict):
        locality = str(loc.get("locality") or "").strip()
        if locality:
            return locality
    return str(circuit_obj.get("circuitName") or "Unknown")


def _atomic_write_json(path: Path, payload: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    tmp.replace(path)


def _fetch_paginated_season(
    client: httpx.Client,
    year: int,
    endpoint: str,
    list_key: str,
    delay_s: float = 0.55,
    max_retries: int = 5,
) -> dict[int, dict[str, Any]]:
    """Fetch full season from Jolpica paginated endpoint, merging races split across pages."""
    offset = 0
    limit = 100
    merged: dict[int, dict[str, Any]] = {}
    total: int | None = None

    while total is None or offset < total:
        url = f"/{year}/{endpoint}.json?limit={limit}&offset={offset}"
        data: dict[str, Any] | None = None
        for attempt in range(max_retries):
            try:
                resp = client.get(url)
                if resp.status_code == 429 and attempt + 1 < max_retries:
                    wait_s = min(60.0, 4.0 * (2**attempt))
                    print(f"  429 on {url}; sleeping {wait_s:.1f}s...", flush=True)
                    time.sleep(wait_s)
                    continue
                resp.raise_for_status()
                data = resp.json()
                break
            except httpx.HTTPError as err:
                if attempt + 1 < max_retries:
                    wait_s = 3.0 * (attempt + 1)
                    time.sleep(wait_s)
                    continue
                raise RuntimeError(f"Jolpica error on {url}") from err
        if data is None:
            break

        mr = data.get("MRData", {})
        total = int(mr.get("total", 0))
        races = mr.get("RaceTable", {}).get("Races", [])
        if not races:
            break

        page_count = 0
        for r in races:
            rnd = int(r["round"])
            rows = r.get(list_key, [])
            page_count += len(rows)
            if rnd not in merged:
                merged[rnd] = {
                    "year": year,
                    "round": rnd,
                    "date": str(r.get("date") or f"{year}-01-01"),
                    "Circuit": r.get("Circuit", {}),
                    list_key: list(rows),
                }
            else:
                merged[rnd][list_key].extend(rows)

        if page_count == 0:
            break
        offset += page_count
        time.sleep(delay_s)

    return merged


def backfill_historical_seasons(
    *,
    years: tuple[int, ...] = (2018, 2019, 2020, 2021, 2022, 2023, 2024),
    hist_dir: Path = DEFAULT_HIST_DIR,
    data_dir: Path = DEFAULT_DATA_DIR,
    delay_s: float = 0.55,
) -> dict[str, object]:
    """Fetch & normalize 2018-2024 official FIA results and 2018-2022 qualifying via Jolpica."""
    if any(y >= 2025 for y in years):
        raise ValueError("Strict holdout rule violated: 2025 and 2026 must never be backfilled.")

    hist_dir.mkdir(parents=True, exist_ok=True)
    # Index existing 2023/2024 OpenF1 directories by (year, circuit) to attach results.json
    openf1_dirs: dict[tuple[int, str], Path] = {}
    if data_dir.is_dir():
        for meta_p in sorted(data_dir.glob("202[34]_*/meta.json")):
            meta = json.loads(meta_p.read_text(encoding="utf-8"))
            openf1_dirs[(int(meta["year"]), str(meta["circuit"]))] = meta_p.parent

    summary_by_year: dict[int, dict[str, int]] = {}
    unclassified_statuses: set[str] = set()

    with httpx.Client(
        base_url=JOLPICA_BASE_URL,
        timeout=httpx.Timeout(25.0, connect=10.0),
        headers={"User-Agent": "f1_core-research/0.2"},
    ) as client:
        for yr in sorted(years):
            # Check if year already completely cached in hist_dir
            existing_yr = list(hist_dir.glob(f"{yr}_*/results.json"))
            yr_marker = hist_dir / f"_year_done_{yr}.json"
            if yr_marker.is_file() and existing_yr:
                cached_info = json.loads(yr_marker.read_text(encoding="utf-8"))
                summary_by_year[yr] = cached_info
                print(f"[{yr}] already cached ({cached_info['races']} races)", flush=True)
                continue

            res_by_round = _fetch_paginated_season(
                client, yr, "results", "Results", delay_s=delay_s
            )
            quali_by_round = (
                _fetch_paginated_season(
                    client, yr, "qualifying", "QualifyingResults", delay_s=delay_s
                )
                if yr <= 2022
                else {}
            )

            yr_races = 0
            yr_starts = 0
            yr_mech = 0
            yr_acc = 0

            for rnd, r_obj in sorted(res_by_round.items()):
                circuit = normalize_circuit_name(r_obj["Circuit"])
                sk = yr * 1000 + rnd
                rdir = hist_dir / f"{yr}_{sk}_{circuit.replace(' ', '_')}"
                raw_results = r_obj.get("Results", [])
                if not raw_results:
                    continue

                norm_results: list[dict[str, object]] = []
                max_laps = 0
                for row in raw_results:
                    drv = row.get("Driver", {})
                    con = row.get("Constructor", {})
                    num_raw = row.get("number") or drv.get("permanentNumber") or "99"
                    try:
                        dn = max(1, int(num_raw))
                    except ValueError:
                        dn = 99
                    status = str(row.get("status") or "Finished")
                    cat = classify_dnf_status(status)
                    if cat == "OTHER" and status.lower() not in (
                        "retired",
                        "disqualified",
                        "withdrew",
                        "did not start",
                        "illness",
                        "excluded",
                    ):
                        unclassified_statuses.add(status)
                    laps_done = int(row.get("laps") or 0)
                    max_laps = max(max_laps, laps_done)
                    grid_raw = int(row.get("grid") or 0)
                    pos_raw = int(row.get("position") or len(norm_results) + 1)
                    norm_results.append(
                        HistoricalDriverResult(
                            driver_number=dn,
                            driver_code=str(drv.get("code") or f"D{dn}"),
                            team_name=str(con.get("name") or "Unknown"),
                            constructor_id=str(con.get("constructorId") or ""),
                            grid_position=max(0, grid_raw),
                            position=max(1, pos_raw),
                            classified_position=str(row.get("positionText") or pos_raw),
                            laps_completed=max(0, laps_done),
                            points=max(0.0, float(row.get("points") or 0.0)),
                            status=status,
                            dnf_category=cat,
                        ).model_dump()
                    )
                    yr_starts += 1
                    if cat == "MECHANICAL":
                        yr_mech += 1
                    elif cat == "ACCIDENT":
                        yr_acc += 1

                _atomic_write_json(
                    rdir / "meta.json",
                    {
                        "session_key": sk,
                        "year": yr,
                        "round_number": rnd,
                        "circuit": circuit,
                        "date": r_obj["date"],
                        "total_laps": max_laps,
                        "split": "train_2024",
                        "notes": "jolpica_backfill",
                    },
                )
                _atomic_write_json(rdir / "results.json", norm_results)

                # Attach official results.json onto matching 2023/2024 OpenF1 train dir
                of1_dir = openf1_dirs.get((yr, circuit))
                if of1_dir is not None:
                    _atomic_write_json(of1_dir / "results.json", norm_results)

                q_obj = quali_by_round.get(rnd)
                if q_obj is not None and q_obj.get("QualifyingResults"):
                    q_parsed: list[
                        tuple[
                            int,
                            int,
                            str,
                            str,
                            float | None,
                            float | None,
                            float | None,
                            float | None,
                        ]
                    ] = []
                    for qrow in q_obj["QualifyingResults"]:
                        drv = qrow.get("Driver", {})
                        con = qrow.get("Constructor", {})
                        try:
                            dn = max(1, int(qrow.get("number") or drv.get("permanentNumber") or 99))
                        except ValueError:
                            dn = 99
                        q1 = parse_lap_time_str(qrow.get("Q1"))
                        q2 = parse_lap_time_str(qrow.get("Q2"))
                        q3 = parse_lap_time_str(qrow.get("Q3"))
                        times = [t for t in (q1, q2, q3) if t is not None]
                        best = min(times) if times else None
                        q_parsed.append(
                            (
                                int(qrow.get("position") or len(q_parsed) + 1),
                                dn,
                                str(drv.get("code") or f"D{dn}"),
                                str(con.get("name") or "Unknown"),
                                q1,
                                q2,
                                q3,
                                best,
                            )
                        )
                    valid_bests = [x[7] for x in q_parsed if x[7] is not None]
                    pole_s = min(valid_bests) if valid_bests else 90.0
                    q_out = [
                        HistoricalQualiResult(
                            driver_number=dn,
                            driver_code=code,
                            team_name=team,
                            position=pos,
                            q1_s=q1,
                            q2_s=q2,
                            q3_s=q3,
                            best_lap_s=best,
                            gap_to_pole_s=round((best - pole_s), 4) if best is not None else 4.0,
                        ).model_dump()
                        for pos, dn, code, team, q1, q2, q3, best in q_parsed
                    ]
                    _atomic_write_json(rdir / "quali_results.json", q_out)

                yr_races += 1

            yr_info = {
                "races": yr_races,
                "car_starts": yr_starts,
                "mechanical_dnfs": yr_mech,
                "accident_dnfs": yr_acc,
            }
            summary_by_year[yr] = yr_info
            _atomic_write_json(yr_marker, yr_info)
            print(f"[{yr}] backfilled: {yr_info}", flush=True)

    return {
        "years": summary_by_year,
        "unclassified_other_statuses": sorted(unclassified_statuses),
    }


def load_historical_results(hist_dir: Path = DEFAULT_HIST_DIR) -> list[HistoricalRaceSummary]:
    """Load all cached 2018-2024 historical race & qualifying summaries sorted chronologically."""
    out: list[HistoricalRaceSummary] = []
    if not hist_dir.is_dir():
        return out
    for meta_p in sorted(hist_dir.glob("20*_*/meta.json")):
        rdir = meta_p.parent
        res_p = rdir / "results.json"
        if not res_p.is_file():
            continue
        meta = json.loads(meta_p.read_text(encoding="utf-8"))
        results = _RESULTS_ADAPTER.validate_json(res_p.read_bytes())
        quali_p = rdir / "quali_results.json"
        quali_results = (
            _QUALI_ADAPTER.validate_json(quali_p.read_bytes()) if quali_p.is_file() else []
        )
        out.append(
            HistoricalRaceSummary(
                session_key=int(meta["session_key"]),
                year=int(meta["year"]),
                round_number=int(meta.get("round_number", 0)),
                circuit=str(meta["circuit"]),
                date=str(meta["date"]),
                total_laps=int(meta.get("total_laps", 55)),
                results=results,
                quali_results=quali_results,
            )
        )
    out.sort(key=lambda r: (r.year, r.round_number, r.session_key))
    return out


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Historical 2018-2024 Jolpica/Ergast backfill.")
    parser.add_argument("--hist-dir", type=Path, default=DEFAULT_HIST_DIR)
    parser.add_argument("--data-dir", type=Path, default=DEFAULT_DATA_DIR)
    args = parser.parse_args(argv)

    rep = backfill_historical_seasons(hist_dir=args.hist_dir, data_dir=args.data_dir)
    print(json.dumps(rep, indent=2), flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
