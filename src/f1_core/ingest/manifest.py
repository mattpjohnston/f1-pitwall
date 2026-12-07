"""Fixed dataset split manifest and complete-cache discovery for whole-event evaluation."""

from __future__ import annotations

import json
from pathlib import Path

from f1_core.core.types import RaceSpec, SplitName

# Fixed before inspecting holdout performance.
RACES: tuple[RaceSpec, ...] = (
    # 2024 Training Set: 8 diverse circuits spanning high-deg, front-limited,
    # low-downforce, high-thermal, and twilight cooling archetypes.
    RaceSpec(9472, 2024, "Sakhir", "2024-03-02", "train_2024", "High abrasive rear-limited deg"),
    RaceSpec(9496, 2024, "Suzuka", "2024-04-07", "train_2024", "High lateral front-limited deg"),
    RaceSpec(9539, 2024, "Catalunya", "2024-06-23", "train_2024", "Balanced high-deg benchmark"),
    RaceSpec(9550, 2024, "Spielberg", "2024-06-30", "train_2024", "Short lap, undercut heavy"),
    RaceSpec(9566, 2024, "Hungaroring", "2024-07-21", "train_2024", "Hot track, tough passing"),
    RaceSpec(9590, 2024, "Monza", "2024-09-01", "train_2024", "Low downforce, 1-vs-2-stop"),
    RaceSpec(9617, 2024, "Austin", "2024-10-20", "train_2024", "Bumpy, mixed compounds"),
    RaceSpec(9662, 2024, "Yas Marina Circuit", "2024-12-08", "train_2024", "Twilight cooling"),
    # 2025 Unseen-Event Holdout (same regulation era, 7 seen circuits + 1 unseen mixed-weather).
    RaceSpec(10014, 2025, "Sakhir", "2025-04-13", "holdout_2025", "Unseen season, high deg"),
    RaceSpec(10006, 2025, "Suzuka", "2025-04-06", "holdout_2025", "Unseen season, front-limited"),
    RaceSpec(9971, 2025, "Catalunya", "2025-06-01", "holdout_2025", "Unseen season, high deg"),
    RaceSpec(9955, 2025, "Spielberg", "2025-06-29", "holdout_2025", "Unseen season, undercut"),
    RaceSpec(9928, 2025, "Hungaroring", "2025-08-03", "holdout_2025", "Unseen season, hot thermal"),
    RaceSpec(9912, 2025, "Monza", "2025-09-07", "holdout_2025", "Unseen season, low drag"),
    RaceSpec(9888, 2025, "Austin", "2025-10-19", "holdout_2025", "Unseen season, bumpy"),
    RaceSpec(
        9947,
        2025,
        "Silverstone",
        "2025-07-06",
        "holdout_2025",
        "Unseen circuit & mixed-weather stress test",
    ),
    # 2026 Regulation-Shift Holdout (new 2026 car/PU/aero regs + brand-new Madrid circuit).
    RaceSpec(11253, 2026, "Suzuka", "2026-03-29", "reg_shift_2026", "2026 regs, seen circuit"),
    RaceSpec(11307, 2026, "Catalunya", "2026-06-14", "reg_shift_2026", "2026 regs, seen circuit"),
    RaceSpec(11342, 2026, "Hungaroring", "2026-07-26", "reg_shift_2026", "2026 regs, seen circuit"),
    RaceSpec(
        11369,
        2026,
        "Madring",
        "2026-09-13",
        "reg_shift_2026",
        "2026 regs + brand-new unseen circuit",
    ),
)

ENDPOINTS: tuple[str, ...] = ("laps", "stints", "pit", "race_control", "weather", "drivers")


def discover_cached_races(
    data_dir: Path,
    require_pits: bool = True,
) -> list[RaceSpec]:
    """Discover all complete locally cached races sorted chronologically by date."""
    specs: list[RaceSpec] = []
    if not data_dir.exists():
        return specs

    for meta_path in sorted(data_dir.glob("*/meta.json")):
        rdir = meta_path.parent
        if not all((rdir / f"{ep}.json").exists() for ep in ENDPOINTS):
            continue
        if (rdir / "laps.json").stat().st_size <= 2 or (rdir / "stints.json").stat().st_size <= 2:
            continue
        if (
            require_pits
            and (rdir / "pit.json").stat().st_size <= 2
            and (rdir / "stints.json").stat().st_size <= 2
        ):
            continue
        raw = json.loads(meta_path.read_text(encoding="utf-8"))
        if not isinstance(raw, dict):
            continue
        year = int(raw["year"])
        split: SplitName = (
            "train_2024" if year <= 2024 else ("holdout_2025" if year == 2025 else "reg_shift_2026")
        )
        specs.append(
            RaceSpec(
                session_key=int(raw["session_key"]),
                year=year,
                circuit=str(raw["circuit"]),
                date=str(raw["date"]),
                split=split,
                notes=str(raw.get("notes") or ""),
            )
        )

    specs.sort(key=lambda s: (s.date, s.session_key))
    return specs


def resolve_race_dir(spec: RaceSpec, data_dir: Path) -> Path:
    """Resolve a race directory inside `data_dir` or `data_dir / 'historical_races'`."""
    slug = f"{spec.year}_{spec.session_key}_{spec.circuit.replace(' ', '_')}"
    direct = data_dir / slug
    if direct.exists():
        return direct
    hist = data_dir / "historical_races" / slug
    if hist.exists():
        return hist
    return direct


def discover_expanded_train_specs(
    data_dir: Path,
    min_year: int = 2018,
    max_year: int = 2024,
) -> list[RaceSpec]:
    """Discover all strictly causal <=2024 training races across OpenF1 + historical archive."""
    capped_max = min(max_year, 2024)
    seen: dict[tuple[int, str, str], RaceSpec] = {}
    # Load OpenF1 canonical races first so they take priority on any overlap.
    for sp in discover_cached_races(data_dir, require_pits=True):
        if min_year <= sp.year <= capped_max:
            seen[(sp.year, sp.circuit, sp.date)] = sp
    hist_dir = data_dir / "historical_races"
    if hist_dir.is_dir():
        for sp in discover_cached_races(hist_dir, require_pits=False):
            if min_year <= sp.year <= capped_max:
                key = (sp.year, sp.circuit, sp.date)
                if key not in seen:
                    seen[key] = sp
    out = list(seen.values())
    out.sort(key=lambda s: (s.date, s.session_key))
    return out
