"""Pre-race circuit grid retention & strictly causal rolling driver/constructor race-craft priors.

Two strictly causal components:
1. Circuit grid retention & overtaking elasticity fitted ONLY on <=2024 historical results
   (identifying street/processional tracks like Monaco/Hungaroring/Suzuka vs passing tracks
   like Spa/Monza/Sakhir/Interlagos).
2. Fixed-hyperparameter causal online driver & constructor race-craft residuals updated ONLY from
   races with `race_date < target_date` (decay parameters fitted strictly on <=2024 CV).
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from pydantic import BaseModel, ConfigDict, Field

from f1_core.core.types import RaceData
from f1_core.ingest.fastf1_backfill import DEFAULT_HIST_DIR, load_historical_results
from f1_core.models.dnf_hazard import _canonical_team


class CircuitPreRacePriors(BaseModel):
    """Pre-race grid-retention and overtaking elasticity fitted strictly on <=2024 races."""

    model_config = ConfigDict(frozen=True, extra="forbid", allow_inf_nan=False)

    global_grid_spearman: float = 0.72
    circuit_retention_mult: dict[str, float] = Field(default_factory=dict)
    circuit_pole_win_rate: dict[str, float] = Field(default_factory=dict)
    global_pole_win_rate: float = 0.44
    n_races_fitted: int = 0

    def elasticity_multiplier(self, circuit: str) -> float:
        """Return multiplier (>1.0 tighter grid lock, <1.0 more race-pace shuffling)."""
        return float(self.circuit_retention_mult.get(circuit, 1.0))


def fit_circuit_prerace_priors(
    hist_dir: Path = DEFAULT_HIST_DIR,
    *,
    max_year: int = 2024,
) -> CircuitPreRacePriors:
    """Fit Empirical-Bayes circuit grid-retention multipliers strictly on <= `max_year` races."""
    capped_max = min(max_year, 2024)
    summaries = [h for h in load_historical_results(hist_dir) if h.year <= capped_max]
    if not summaries:
        return CircuitPreRacePriors()

    pole_wins_by_c: dict[str, list[float]] = {}
    corr_by_c: dict[str, list[float]] = {}
    all_corrs: list[float] = []
    all_poles: list[float] = []

    for hr in summaries:
        grids: list[float] = []
        finishes: list[float] = []
        for res in hr.results:
            gp = float(res.grid_position if 1 <= res.grid_position <= 20 else 20)
            fp = float(min(max(res.position, 1), 20))
            grids.append(gp)
            finishes.append(fp)
            if res.grid_position == 1:
                w = 1.0 if res.position == 1 else 0.0
                pole_wins_by_c.setdefault(hr.circuit, []).append(w)
                all_poles.append(w)
        if len(grids) >= 10:
            g_arr = np.asarray(grids, dtype=float)
            f_arr = np.asarray(finishes, dtype=float)
            sd_g = float(np.std(g_arr))
            sd_f = float(np.std(f_arr))
            if sd_g > 1e-6 and sd_f > 1e-6:
                c = float(np.corrcoef(g_arr, f_arr)[0, 1])
                if math.isfinite(c):
                    corr_by_c.setdefault(hr.circuit, []).append(c)
                    all_corrs.append(c)

    glob_corr = float(np.mean(all_corrs)) if all_corrs else 0.72
    glob_pole = float(np.mean(all_poles)) if all_poles else 0.44

    ret_mult: dict[str, float] = {}
    pole_rates: dict[str, float] = {}
    shrink_n = 5.0
    for circ, cs in sorted(corr_by_c.items()):
        c_emp = (sum(cs) + shrink_n * glob_corr) / (len(cs) + shrink_n)
        mult = float(np.clip(c_emp / max(glob_corr, 0.25), 0.78, 1.25))
        ret_mult[circ] = round(mult, 4)

    for circ, ps in sorted(pole_wins_by_c.items()):
        p_emp = (sum(ps) + 6.0 * glob_pole) / (len(ps) + 6.0)
        pole_rates[circ] = round(float(np.clip(p_emp, 0.15, 0.75)), 4)

    return CircuitPreRacePriors(
        global_grid_spearman=round(glob_corr, 4),
        circuit_retention_mult=ret_mult,
        circuit_pole_win_rate=pole_rates,
        global_pole_win_rate=round(glob_pole, 4),
        n_races_fitted=len(summaries),
    )


@dataclass(frozen=True)
class CausalFormSnapshot:
    """Causal pre-race driver & team pace offsets (s/lap relative to expected grid slot)."""

    driver_pace_offset_s: dict[str, float]  # driver_code -> pace adj (negative = faster than grid)
    team_pace_offset_s: dict[str, float]  # canonical team -> pace adj


def build_causal_form_snapshots(
    races_chronological: list[tuple[str, int, list[tuple[str, str, int, int, str]]]],
    *,
    half_life_days: float = 150.0,
    max_pace_adj_s: float = 0.22,
) -> dict[tuple[str, int], CausalFormSnapshot]:
    """Replay `(date, session_key, [(driver_code, team, grid_pos, finish_pos, status)])` causally.

    For every race `(date, sk)`, predictions use ONLY races strictly with `prev_date < date`.
    Measures residual racecraft gain (`(finish_pos - grid_pos)` clamped) converted conservatively
    into s/lap adjustment (`-` = stronger race-day pace than Saturday grid suggests).
    """
    from datetime import date as dt_date

    ordered = sorted(races_chronological, key=lambda x: (x[0], x[1]))
    drv_hist: dict[str, list[tuple[int, float]]] = {}
    team_hist: dict[str, list[tuple[int, float]]] = {}
    snapshots: dict[tuple[str, int], CausalFormSnapshot] = {}

    for date_str, sk, rows in ordered:
        cur_ord = dt_date.fromisoformat(date_str[:10]).toordinal()
        drv_off: dict[str, float] = {}
        team_off: dict[str, float] = {}

        for code, events in drv_hist.items():
            num, den = 0.0, 4.0
            for prev_ord, gain in events:
                age_d = max(0, cur_ord - prev_ord)
                if age_d <= 0:
                    continue
                w = math.exp(-math.log(2.0) * (age_d / half_life_days))
                num += w * gain
                den += w
            # 1 position gained in race ~ 0.025 s/lap latent racecraft pace edge
            raw_s = -(num / den) * 0.025
            drv_off[code] = float(np.clip(raw_s, -max_pace_adj_s, max_pace_adj_s))

        for t_canon, events in team_hist.items():
            num, den = 0.0, 6.0
            for prev_ord, gain in events:
                age_d = max(0, cur_ord - prev_ord)
                if age_d <= 0:
                    continue
                w = math.exp(-math.log(2.0) * (age_d / half_life_days))
                num += w * gain
                den += w
            raw_s = -(num / den) * 0.025
            team_off[t_canon] = float(np.clip(raw_s, -max_pace_adj_s, max_pace_adj_s))

        snapshots[(date_str, sk)] = CausalFormSnapshot(
            driver_pace_offset_s=drv_off,
            team_pace_offset_s=team_off,
        )

        # Update causal rolling history strictly AFTER emitting snapshot for `(date_str, sk)`
        for code, team, grid_pos, finish_pos, status in rows:
            if grid_pos <= 0 or finish_pos <= 0:
                continue
            low_s = status.strip().lower()
            is_fin = low_s in ("finished", "lapped", "") or low_s.startswith("+")
            if not is_fin:
                continue
            # Positive gain = beat qualifying grid slot in race trim
            gain = float(np.clip(float(grid_pos - finish_pos), -8.0, 8.0))
            drv_hist.setdefault(code.upper(), []).append((cur_ord, gain))
            team_hist.setdefault(_canonical_team(team), []).append((cur_ord, gain))

    return snapshots


def build_all_causal_form_snapshots(
    races: list[RaceData],
    *,
    hist_dir: Path = DEFAULT_HIST_DIR,
    half_life_days: float = 150.0,
    max_pace_adj_s: float = 0.22,
) -> dict[tuple[str, int], CausalFormSnapshot]:
    """Build strictly causal pre-race form snapshots across 2018-2024 history + cached races."""
    events_by_key: dict[tuple[int, int], tuple[str, int, list[tuple[str, str, int, int, str]]]] = {}
    for hr in load_historical_results(hist_dir):
        if not hr.date:
            continue
        rows = [
            (r.driver_code, r.team_name, r.grid_position, r.position, r.status) for r in hr.results
        ]
        events_by_key[(hr.year, hr.session_key)] = (hr.date[:10], hr.session_key, rows)

    for race in races:
        key = (race.spec.year, race.spec.session_key)
        if key in events_by_key or not race.spec.date or not race.laps:
            continue
        last_by_drv: dict[int, tuple[int, float, int, str, str]] = {}
        lap1_pos: dict[int, int] = {}
        for lp in race.laps:
            if lp.lap_number == 1:
                lap1_pos[lp.driver_number] = lp.race_position_finish
            prev = last_by_drv.get(lp.driver_number)
            if prev is None or lp.lap_number > prev[0]:
                last_by_drv[lp.driver_number] = (
                    lp.lap_number,
                    lp.finish_ts,
                    lp.race_position_finish,
                    lp.driver_code,
                    lp.team_name,
                )
        ordered_drv = sorted(
            last_by_drv.items(),
            key=lambda kv: (-kv[1][0], kv[1][1], kv[1][2]),
        )
        rows = []
        for idx, (dn, (l_done, _ts, _pos, code, team)) in enumerate(ordered_drv, start=1):
            g_pos = lap1_pos.get(dn, idx)
            status = "Finished" if l_done >= max(1, int(0.85 * race.total_laps)) else "DNF"
            rows.append((code, team, g_pos, idx, status))
        events_by_key[key] = (race.spec.date[:10], race.spec.session_key, rows)

    return build_causal_form_snapshots(
        list(events_by_key.values()),
        half_life_days=half_life_days,
        max_pace_adj_s=max_pace_adj_s,
    )
