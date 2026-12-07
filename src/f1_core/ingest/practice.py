"""Causal weekend FP2/FP1 practice-to-race prior bridge.

Extracts circuit-and-weekend-specific compound pace offsets (SOFT vs MEDIUM vs HARD)
and long-run degradation priors strictly from practice sessions completed BEFORE
Sunday race lights out.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np

from f1_core.core.types import DRY_COMPOUNDS, RaceSpec
from f1_core.ingest.manifest import resolve_race_dir
from f1_core.ingest.schemas import (
    RawStintPayload,
    load_laps_json,
    load_practice_meta_json,
    load_stints_json,
)
from f1_core.models.pace_bayes import PriorParams


@dataclass(frozen=True)
class PracticePriors:
    session_name: str
    session_key: int
    compound_offset_vs_medium: dict[str, float]
    n_pairs_by_compound: dict[str, int]
    long_run_slope: dict[str, float]
    n_long_runs: dict[str, int]


def _race_dir(spec: RaceSpec, data_dir: Path) -> Path:
    return resolve_race_dir(spec, data_dir)


def load_practice_priors(
    spec: RaceSpec,
    data_dir: Path,
    fallback_priors: PriorParams,
    shrink_k: float = 4.0,
) -> PracticePriors | None:
    """Compute weekend compound offsets & long-run slopes strictly from cached FP2/FP1."""
    rdir = _race_dir(spec, data_dir)
    meta_p = rdir / "practice_meta.json"
    laps_p = rdir / "practice_laps.json"
    stints_p = rdir / "practice_stints.json"
    if not (meta_p.exists() and laps_p.exists() and stints_p.exists()):
        return None

    meta = load_practice_meta_json(meta_p)
    raw_laps = load_laps_json(laps_p)
    raw_stints = load_stints_json(stints_p)
    if not raw_laps or not raw_stints:
        return None

    stints_by_driver: dict[int, list[RawStintPayload]] = {}
    for s in raw_stints:
        stints_by_driver.setdefault(s.driver_number, []).append(s)
    for stints in stints_by_driver.values():
        stints.sort(key=lambda x: x.stint_number)

    def lookup_stint(dn: int, ln: int) -> tuple[int, str, int, int]:
        chosen: RawStintPayload | None = None
        for s in stints_by_driver.get(dn, []):
            if (s.lap_start or 1) <= ln:
                chosen = s
            else:
                break
        if chosen is None:
            return (1, "UNKNOWN", ln, 0)
        s_start = chosen.lap_start or 1
        age0 = chosen.tyre_age_at_start or 0
        comp = (chosen.compound or "UNKNOWN").upper()
        return (chosen.stint_number, comp, max(1, ln - s_start + 1), max(0, age0 + ln - s_start))

    valid_durs: list[float] = []
    parsed: list[tuple[int, int, int, str, int, float]] = []
    for r in raw_laps:
        if r.lap_duration is None or r.is_pit_out_lap or not (55.0 <= r.lap_duration <= 135.0):
            continue
        stint_num, comp, _, tyre_age = lookup_stint(r.driver_number, r.lap_number)
        if comp not in DRY_COMPOUNDS:
            continue
        valid_durs.append(r.lap_duration)
        parsed.append((r.driver_number, r.lap_number, stint_num, comp, tyre_age, r.lap_duration))

    if len(valid_durs) < 20:
        return None

    fast_ref = float(np.percentile(valid_durs, 25))
    clean_laps = [row for row in parsed if row[5] <= fast_ref * 1.11]

    by_stint: dict[tuple[int, int], list[tuple[int, str, int, float]]] = {}
    for dn, ln, snum, comp, age, dur in clean_laps:
        by_stint.setdefault((dn, snum), []).append((ln, comp, age, dur))

    # Separate short runs (<=4 laps, low-fuel quali sims) from long runs (>=5 laps,
    # high-fuel race sims) so we never subtract a low-fuel Soft from a high-fuel Medium.
    short_run_best: dict[int, dict[str, float]] = {}
    long_run_med: dict[int, dict[str, float]] = {}
    slopes_by_comp: dict[str, list[float]] = {c: [] for c in DRY_COMPOUNDS}

    for (dn, _), rows in by_stint.items():
        rows.sort(key=lambda x: x[0])
        comp = rows[0][1]
        durs = [x[3] for x in rows]

        if len(rows) >= 5:
            med = float(np.median(durs))
            lr = [x for x in rows if abs(x[3] - med) <= 2.5]
            if len(lr) >= 5:
                ages = np.array([float(x[2]) for x in lr], dtype=float)
                ys = np.array([x[3] for x in lr], dtype=float)
                long_run_med.setdefault(dn, {})[comp] = float(np.median(ys))
                da = ages - ages.mean()
                denom = float(np.dot(da, da))
                if denom >= 8.0:
                    slope = float(np.dot(da, ys - ys.mean()) / denom) + (
                        fallback_priors.fuel_burn_s_per_lap
                    )
                    if -0.05 <= slope <= 0.35:
                        slopes_by_comp[comp].append(slope)
        else:
            best_lap = min(durs)
            prev_best = short_run_best.setdefault(dn, {}).get(comp)
            if prev_best is None or best_lap < prev_best:
                short_run_best[dn][comp] = best_lap

    diffs_vs_med: dict[str, list[float]] = {"SOFT": [], "HARD": []}
    for source in (long_run_med, short_run_best):
        for comp_map in source.values():
            if "MEDIUM" not in comp_map:
                continue
            m_pace = comp_map["MEDIUM"]
            for target_c in ("SOFT", "HARD"):
                if target_c in comp_map:
                    delta = comp_map[target_c] - m_pace
                    if -1.5 <= delta <= 1.5:
                        diffs_vs_med[target_c].append(delta)

    fb_off = fallback_priors.compound_pace_offset_vs_medium
    offsets: dict[str, float] = {"MEDIUM": 0.0, "INTERMEDIATE": 0.0, "WET": 0.0}
    n_pairs: dict[str, int] = {"MEDIUM": 0}
    eff_shrink = max(shrink_k, 6.0)
    for c in ("SOFT", "HARD"):
        vals = diffs_vs_med[c]
        n = len(vals)
        n_pairs[c] = n
        prior_val = fb_off.get(c, -0.35 if c == "SOFT" else 0.35)
        if n >= 2:
            emp = float(np.clip(float(np.median(vals)), -1.0, 1.0))
            offsets[c] = float((n * emp + eff_shrink * prior_val) / (n + eff_shrink))
        else:
            offsets[c] = prior_val

    lr_slopes: dict[str, float] = {}
    n_lrs: dict[str, int] = {}
    for c in DRY_COMPOUNDS:
        sv = slopes_by_comp[c]
        n_lrs[c] = len(sv)
        prior_s, _ = fallback_priors.slope_prior(spec.circuit, c)
        if len(sv) >= 2:
            emp_s = float(np.median(sv))
            lr_slopes[c] = float((len(sv) * emp_s + 3.0 * prior_s) / (len(sv) + 3.0))
        else:
            lr_slopes[c] = prior_s

    return PracticePriors(
        session_name=meta.session_name,
        session_key=meta.session_key,
        compound_offset_vs_medium=offsets,
        n_pairs_by_compound=n_pairs,
        long_run_slope=lr_slopes,
        n_long_runs=n_lrs,
    )


def compute_weekend_tyre_allocation(race_dir: Path | None) -> dict[int, dict[str, int]]:
    """Derive remaining unused dry tyre sets (SOFT/MEDIUM/HARD) before lights out."""
    if race_dir is None or not race_dir.exists():
        return {}
    fp3_p = race_dir / "fp3_stints.json"
    is_sprint = fp3_p.exists() and len(load_stints_json(fp3_p)) == 0
    base_alloc = (
        {"SOFT": 6, "MEDIUM": 4, "HARD": 2} if is_sprint else {"SOFT": 8, "MEDIUM": 3, "HARD": 2}
    )
    used_new: dict[int, dict[str, int]] = {}
    stint_files = ["fp1_stints.json", "fp2_stints.json", "fp3_stints.json", "quali_stints.json"]
    if not (race_dir / "fp2_stints.json").exists() and (race_dir / "practice_stints.json").exists():
        stint_files[1] = "practice_stints.json"
    for fname in stint_files:
        fpath = race_dir / fname
        if not fpath.exists():
            continue
        for st in load_stints_json(fpath):
            comp = (st.compound or "").upper()
            if comp not in DRY_COMPOUNDS:
                continue
            if (st.tyre_age_at_start or 0) <= 1:
                counts = used_new.setdefault(st.driver_number, {"SOFT": 0, "MEDIUM": 0, "HARD": 0})
                counts[comp] += 1
    return {
        dn: {c: max(0, base_alloc[c] - used_new[dn][c]) for c in ("SOFT", "MEDIUM", "HARD")}
        for dn in used_new
    }
