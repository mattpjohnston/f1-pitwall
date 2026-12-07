"""Polite, idempotent OpenF1 snapshot fetcher (Race + FP2/FP1 practice cache)."""

from __future__ import annotations

import argparse
import json
import shutil
import sys
import time
from datetime import UTC, datetime
from pathlib import Path

import httpx
from pydantic import BaseModel, ConfigDict, TypeAdapter

from f1_core.core.types import RaceSpec, SplitName
from f1_core.ingest.manifest import ENDPOINTS, RACES, discover_cached_races

BASE_URL = "https://api.openf1.org/v1"
DEFAULT_DATA_DIR = Path(__file__).resolve().parents[3] / "data"
PRACTICE_ENDPOINTS: tuple[str, ...] = ("laps", "stints")


class _SessionSummary(BaseModel):
    model_config = ConfigDict(frozen=True, extra="ignore")

    session_key: int
    meeting_key: int = 0
    session_name: str = ""
    circuit_short_name: str = "Unknown"
    date_start: str = ""
    date_end: str = ""
    is_cancelled: bool = False


_SESSION_LIST_ADAPTER: TypeAdapter[list[_SessionSummary]] = TypeAdapter(list[_SessionSummary])


def _get_bytes(client: httpx.Client, path: str, max_retries: int = 6) -> bytes:
    for attempt in range(max_retries):
        try:
            resp = client.get(path)
            if resp.status_code == 404:
                # OpenF1 returns 404 {"detail": "No results found."} for empty/unrecorded tables.
                return b"[]"
            if resp.status_code == 429 and attempt + 1 < max_retries:
                wait_s = min(60.0, 2.5 * (2**attempt))
                print(f"  429 rate-limited on {path}; sleeping {wait_s:.1f}s...", flush=True)
                time.sleep(wait_s)
                continue
            resp.raise_for_status()
            return resp.content
        except httpx.HTTPError as err:
            if attempt + 1 < max_retries:
                wait_s = min(30.0, 3.0 * (attempt + 1))
                print(f"  transient error {err}; retrying in {wait_s:.1f}s...", flush=True)
                time.sleep(wait_s)
                continue
            raise RuntimeError(f"HTTP error fetching {path}") from err
    raise RuntimeError(f"Exhausted retries for {path}")


def _race_dir(race: RaceSpec, data_dir: Path) -> Path:
    return data_dir / f"{race.year}_{race.session_key}_{race.circuit.replace(' ', '_')}"


def fetch_race(
    client: httpx.Client,
    race: RaceSpec,
    data_dir: Path = DEFAULT_DATA_DIR,
    delay_s: float = 2.15,
) -> Path:
    race_dir = _race_dir(race, data_dir)
    race_dir.mkdir(parents=True, exist_ok=True)
    meta_path = race_dir / "meta.json"
    if not meta_path.exists():
        meta_path.write_text(
            json.dumps(
                {
                    "session_key": race.session_key,
                    "year": race.year,
                    "circuit": race.circuit,
                    "date": race.date,
                    "split": race.split,
                    "notes": race.notes,
                },
                indent=2,
            ),
            encoding="utf-8",
        )

    for ep in ENDPOINTS:
        out_path = race_dir / f"{ep}.json"
        if out_path.exists() and out_path.stat().st_size > 2:
            continue
        raw = _get_bytes(client, f"/{ep}?session_key={race.session_key}")
        tmp_path = out_path.with_suffix(".json.tmp")
        tmp_path.write_bytes(raw)
        tmp_path.replace(out_path)
        time.sleep(delay_s)

    return race_dir


def _build_practice_lookup(
    client: httpx.Client,
    years: set[int],
    delay_s: float = 2.15,
) -> dict[int, tuple[int, str]]:
    """Map race_session_key -> (practice_session_key, practice_session_name) via meeting_key."""
    mapping: dict[int, tuple[int, str]] = {}
    for yr in sorted(years):
        raw = _get_bytes(client, f"/sessions?year={yr}")
        sessions = _SESSION_LIST_ADAPTER.validate_json(raw)
        time.sleep(delay_s)
        by_meeting: dict[int, list[_SessionSummary]] = {}
        for s in sessions:
            by_meeting.setdefault(s.meeting_key, []).append(s)
        for m_sessions in by_meeting.values():
            race_sk: int | None = None
            fp2: tuple[int, str] | None = None
            fp1: tuple[int, str] | None = None
            for s in m_sessions:
                if s.session_name == "Race":
                    race_sk = s.session_key
                elif s.session_name == "Practice 2":
                    fp2 = (s.session_key, s.session_name)
                elif s.session_name == "Practice 1":
                    fp1 = (s.session_key, s.session_name)
            chosen = fp2 if fp2 is not None else fp1
            if race_sk is not None and chosen is not None:
                mapping[race_sk] = chosen
    return mapping


def fetch_practice_for_race(
    client: httpx.Client,
    race: RaceSpec,
    practice_info: tuple[int, str] | None,
    data_dir: Path = DEFAULT_DATA_DIR,
    delay_s: float = 2.15,
) -> bool:
    if practice_info is None:
        return False
    p_sk, p_name = practice_info
    race_dir = _race_dir(race, data_dir)
    race_dir.mkdir(parents=True, exist_ok=True)
    pmeta = race_dir / "practice_meta.json"
    if not pmeta.exists():
        pmeta.write_text(
            json.dumps({"session_key": p_sk, "session_name": p_name}, indent=2),
            encoding="utf-8",
        )
    for ep in PRACTICE_ENDPOINTS:
        out_path = race_dir / f"practice_{ep}.json"
        if out_path.exists() and out_path.stat().st_size > 2:
            continue
        raw = _get_bytes(client, f"/{ep}?session_key={p_sk}")
        tmp_path = out_path.with_suffix(".json.tmp")
        tmp_path.write_bytes(raw)
        tmp_path.replace(out_path)
        time.sleep(delay_s)
    return True


def discover_all_season_races(
    client: httpx.Client,
    years: tuple[int, ...] = (2023, 2024, 2025, 2026),
    delay_s: float = 2.15,
) -> list[RaceSpec]:
    """Discover all completed, non-cancelled races across 2023-2026 from OpenF1."""
    out: list[RaceSpec] = []
    now_utc = datetime.now(tz=UTC)
    for yr in years:
        raw = _get_bytes(client, f"/sessions?year={yr}&session_name=Race")
        sessions = _SESSION_LIST_ADAPTER.validate_json(raw)
        time.sleep(delay_s)
        split: SplitName = (
            "train_2024" if yr <= 2024 else ("holdout_2025" if yr == 2025 else "reg_shift_2026")
        )
        for s in sessions:
            if s.is_cancelled:
                continue
            if s.date_start:
                try:
                    start_dt = datetime.fromisoformat(s.date_start)
                    if start_dt > now_utc:
                        continue
                except ValueError:
                    pass
            out.append(RaceSpec(s.session_key, yr, s.circuit_short_name, s.date_start[:10], split))
    return out


def _atomic_write(path: Path, raw: bytes) -> None:
    tmp_path = path.with_suffix(path.suffix + ".tmp")
    tmp_path.write_bytes(raw)
    tmp_path.replace(path)


def _load_or_fetch_sessions_index(
    client: httpx.Client,
    year: int,
    data_dir: Path,
    delay_s: float,
) -> list[_SessionSummary]:
    cache_path = data_dir / f"_sessions_index_{year}.json"
    if cache_path.is_file() and cache_path.stat().st_size > 2:
        return _SESSION_LIST_ADAPTER.validate_json(cache_path.read_bytes())
    raw = _get_bytes(client, f"/sessions?year={year}")
    _atomic_write(cache_path, raw)
    time.sleep(delay_s)
    return _SESSION_LIST_ADAPTER.validate_json(raw)


def fetch_weekend_sessions(
    client: httpx.Client,
    data_dir: Path = DEFAULT_DATA_DIR,
    delay_s: float = 2.05,
    quali_only: bool = False,
) -> dict[str, int]:
    """Idempotently cache Qualifying, starting grid, and FP1/FP2/FP3 for all cached races."""
    races = discover_cached_races(data_dir, require_pits=False)
    years = sorted({r.year for r in races})
    sessions_by_sk: dict[int, _SessionSummary] = {}
    by_meeting: dict[int, list[_SessionSummary]] = {}
    for yr in years:
        for s in _load_or_fetch_sessions_index(client, yr, data_dir, delay_s):
            sessions_by_sk[s.session_key] = s
            by_meeting.setdefault(s.meeting_key, []).append(s)

    stats: dict[str, int] = {
        "races": len(races),
        "quali_ok": 0,
        "starting_grid_ok": 0,
        "fp1_ok": 0,
        "fp2_ok": 0,
        "fp3_ok": 0,
    }

    def _fetch_if_missing(out_path: Path, endpoint: str) -> bool:
        if out_path.is_file() and out_path.stat().st_size > 2:
            return True
        if out_path.is_file() and out_path.name == "starting_grid.json":
            return False
        raw = _get_bytes(client, endpoint)
        _atomic_write(out_path, raw)
        time.sleep(delay_s)
        return out_path.stat().st_size > 2

    # First pass: local practice copies + Qualifying + starting_grid across all races.
    meeting_sessions_map: list[tuple[RaceSpec, Path, dict[str, _SessionSummary]]] = []
    for race in races:
        rdir = _race_dir(race, data_dir)
        race_sess = sessions_by_sk.get(race.session_key)
        if race_sess is None:
            continue
        m_map = {
            s.session_name: s
            for s in by_meeting.get(race_sess.meeting_key, [])
            if not s.is_cancelled
        }
        meeting_sessions_map.append((race, rdir, m_map))

        # Copy existing practice_laps/stints locally to matching fp1/fp2 without API calls.
        pmeta_p = rdir / "practice_meta.json"
        if pmeta_p.is_file():
            pmeta = json.loads(pmeta_p.read_text(encoding="utf-8"))
            pname = str(pmeta.get("session_name", ""))
            tag = "fp2" if pname == "Practice 2" else ("fp1" if pname == "Practice 1" else None)
            if tag is not None:
                for kind in ("laps", "stints"):
                    src = rdir / f"practice_{kind}.json"
                    dst = rdir / f"{tag}_{kind}.json"
                    if src.is_file() and src.stat().st_size > 2 and not dst.is_file():
                        shutil.copy2(src, dst)

        q_sess = m_map.get("Qualifying")
        if q_sess is not None:
            qmeta_p = rdir / "quali_meta.json"
            if not qmeta_p.is_file():
                _atomic_write(
                    qmeta_p,
                    json.dumps(
                        {
                            "session_key": q_sess.session_key,
                            "year": race.year,
                            "circuit": race.circuit,
                            "date_start": q_sess.date_start,
                            "date_end": q_sess.date_end,
                        },
                        indent=2,
                    ).encode("utf-8"),
                )
            q_laps_ok = _fetch_if_missing(
                rdir / "quali_laps.json", f"/laps?session_key={q_sess.session_key}"
            )
            _fetch_if_missing(
                rdir / "quali_stints.json", f"/stints?session_key={q_sess.session_key}"
            )
            sg_ok = _fetch_if_missing(
                rdir / "starting_grid.json", f"/starting_grid?session_key={q_sess.session_key}"
            )
            if q_laps_ok:
                stats["quali_ok"] += 1
            if sg_ok:
                stats["starting_grid_ok"] += 1

    print(
        f"Qualifying pass complete: quali={stats['quali_ok']}/{len(races)}, "
        f"starting_grid={stats['starting_grid_ok']}/{len(races)}",
        flush=True,
    )
    if quali_only:
        return stats

    # Second pass: FP1 / FP2 / FP3 laps & stints.
    for _race, rdir, m_map in meeting_sessions_map:
        for s_name, tag in (("Practice 1", "fp1"), ("Practice 2", "fp2"), ("Practice 3", "fp3")):
            ps = m_map.get(s_name)
            if ps is None:
                continue
            ok_laps = _fetch_if_missing(
                rdir / f"{tag}_laps.json", f"/laps?session_key={ps.session_key}"
            )
            _fetch_if_missing(rdir / f"{tag}_stints.json", f"/stints?session_key={ps.session_key}")
            if ok_laps:
                stats[f"{tag}_ok"] += 1

    print(
        f"Practice pass complete: fp1={stats['fp1_ok']}, fp2={stats['fp2_ok']}, "
        f"fp3={stats['fp3_ok']}",
        flush=True,
    )
    return stats


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Polite idempotent OpenF1 snapshot fetcher.")
    parser.add_argument(
        "--all-seasons",
        action="store_true",
        help="Fetch all active 2023-2026 races (~90 races) instead of the 20-race manifest.",
    )
    parser.add_argument(
        "--with-practice",
        action="store_true",
        help="Also fetch matching FP2 (or FP1 on sprint weekends) laps & stints.",
    )
    parser.add_argument(
        "--weekend-sessions",
        action="store_true",
        help="Cache Qualifying, starting_grid, and FP1/FP2/FP3 for all cached races.",
    )
    parser.add_argument(
        "--quali-only",
        action="store_true",
        help="When used with --weekend-sessions, fetch Qualifying and starting_grid only.",
    )
    args = parser.parse_args(argv)

    data_dir = DEFAULT_DATA_DIR
    t0 = time.monotonic()

    timeout = httpx.Timeout(30.0, connect=10.0)
    with httpx.Client(
        base_url=BASE_URL,
        timeout=timeout,
        headers={"User-Agent": "f1_core-research/0.2"},
    ) as client:
        if args.weekend_sessions:
            stats = fetch_weekend_sessions(client, data_dir=data_dir, quali_only=args.quali_only)
            print(f"Weekend sessions summary: {json.dumps(stats)}", flush=True)
            print(f"Done in {time.monotonic() - t0:.1f}s.", flush=True)
            return 0
        races = discover_all_season_races(client) if args.all_seasons else list(RACES)

        practice_map: dict[int, tuple[int, str]] = {}
        if args.with_practice:
            print("Resolving FP2/FP1 practice session keys...", flush=True)
            practice_map = _build_practice_lookup(client, {r.year for r in races})

        for idx, race in enumerate(races, start=1):
            print(
                f"[{idx:02d}/{len(races)}] {race.year} {race.circuit} "
                f"(sk={race.session_key}, {race.split})...",
                flush=True,
            )
            race_dir = fetch_race(client, race, data_dir=data_dir)
            laps = json.loads((race_dir / "laps.json").read_text(encoding="utf-8"))
            stints = json.loads((race_dir / "stints.json").read_text(encoding="utf-8"))
            pits = json.loads((race_dir / "pit.json").read_text(encoding="utf-8"))
            p_note = ""
            if args.with_practice:
                ok = fetch_practice_for_race(
                    client, race, practice_map.get(race.session_key), data_dir
                )
                p_note = f", practice={'ok' if ok else 'none'}"
            print(
                f"    cached: laps={len(laps)}, stints={len(stints)}, pits={len(pits)}{p_note}",
                flush=True,
            )
    print(f"Done in {time.monotonic() - t0:.1f}s.", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
