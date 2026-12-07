"""Polite, idempotent OpenF1 snapshot fetcher (Race + FP2/FP1 practice cache)."""

from __future__ import annotations

import argparse
import json
import sys
import time
from datetime import UTC, datetime
from pathlib import Path

import httpx
from pydantic import BaseModel, ConfigDict, TypeAdapter

from f1_core.core.types import RaceSpec, SplitName
from f1_core.ingest.manifest import ENDPOINTS, RACES

BASE_URL = "https://api.openf1.org/v1"
DEFAULT_DATA_DIR = Path(__file__).resolve().parents[2] / "data"
PRACTICE_ENDPOINTS: tuple[str, ...] = ("laps", "stints")


class _SessionSummary(BaseModel):
    model_config = ConfigDict(frozen=True, extra="ignore")

    session_key: int
    meeting_key: int = 0
    session_name: str = ""
    circuit_short_name: str = "Unknown"
    date_start: str = ""
    is_cancelled: bool = False


_SESSION_LIST_ADAPTER: TypeAdapter[list[_SessionSummary]] = TypeAdapter(list[_SessionSummary])


def _get_bytes(client: httpx.Client, path: str, max_retries: int = 5) -> bytes:
    for attempt in range(max_retries):
        try:
            resp = client.get(path)
            if resp.status_code == 404:
                # OpenF1 returns 404 {"detail": "No results found."} for empty/unrecorded tables.
                return b"[]"
            if resp.status_code == 429 and attempt + 1 < max_retries:
                wait_s = 5.0 * (attempt + 1)
                print(f"  429 rate-limited on {path}; sleeping {wait_s:.1f}s...", flush=True)
                time.sleep(wait_s)
                continue
            resp.raise_for_status()
            return resp.content
        except httpx.HTTPError as err:
            if attempt + 1 < max_retries:
                wait_s = 3.0 * (attempt + 1)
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
    args = parser.parse_args(argv)

    data_dir = DEFAULT_DATA_DIR
    t0 = time.monotonic()

    timeout = httpx.Timeout(30.0, connect=10.0)
    with httpx.Client(
        base_url=BASE_URL,
        timeout=timeout,
        headers={"User-Agent": "f1_core-research/0.2"},
    ) as client:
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
