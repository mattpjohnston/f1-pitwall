"""Empirical-Bayes DNF attrition hazard, SC-given-DNF coupling, and Markov rain rates.

Trained strictly on <= 2024 data (2022-2024 ground-effect historical retirements from
`data/historical_fastf1/` plus 2023-2024 OpenF1 causal weather/SC coupling). 2025 and 2026
remain strictly untouched holdouts.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
from pydantic import BaseModel, ConfigDict, Field

from f1_core.core.types import RaceData
from f1_core.ingest.fastf1_backfill import (
    DEFAULT_HIST_DIR,
    HistoricalRaceSummary,
    load_historical_results,
)


class DNFHazardModelBundle(BaseModel):
    """Serializable per-lap DNF attrition, SC coupling, and weather Markov bundle."""

    model_config = ConfigDict(frozen=True, extra="forbid", allow_inf_nan=False)

    global_dnf_per_lap: float = Field(gt=0.0, lt=0.05)
    circuit_dnf_rates: dict[str, float]
    team_dnf_rates: dict[str, float]
    p_sc_given_dnf: float = Field(ge=0.15, le=0.65)
    weather_dry_to_rain_rate: float = Field(ge=0.0, le=0.1)
    weather_rain_to_dry_rate: float = Field(ge=0.0, le=0.2)
    wet_trans_matrix: list[list[float]] = Field(
        default_factory=lambda: [
            [0.996, 0.003, 0.001],
            [0.140, 0.780, 0.080],
            [0.015, 0.095, 0.890],
        ]
    )
    circuit_viable_laps: dict[str, list[float]] = Field(default_factory=dict)
    global_viable_laps: list[float] = Field(default_factory=lambda: [22.0, 32.0, 42.0])
    rain_multiplier: float = Field(default=1.35, ge=1.0, le=3.0)
    lap1_multiplier: float = Field(default=2.2, ge=1.0, le=5.0)
    train_years: tuple[int, int] = (2022, 2024)
    n_train_car_starts: int = 0

    def viable_laps_for_circuit(self, circuit: str) -> list[float]:
        """Return circuit-specific Empirical-Bayes [SOFT, MEDIUM, HARD] durable stint lengths."""
        vals = self.circuit_viable_laps.get(circuit)
        if vals is not None and len(vals) == 3:
            return [float(vals[0]), float(vals[1]), float(vals[2])]
        return list(self.global_viable_laps)

    def predict_car_dnf_per_lap(
        self,
        *,
        circuit: str,
        team_name: str,
        lap: int,
        total_laps: int,
        rainfall: int = 0,
    ) -> float:
        """Predict empirical-Bayes per-lap DNF probability for one car."""
        base = max(self.global_dnf_per_lap, 1e-5)
        c_rate = self.circuit_dnf_rates.get(circuit, base)
        t_rate = self.team_dnf_rates.get(team_name, base)
        rate = base * ((c_rate / base) ** 0.55) * ((t_rate / base) ** 0.55)
        if lap <= 1:
            rate *= self.lap1_multiplier
        elif lap >= max(1, total_laps - 3):
            rate *= 1.05
        if rainfall > 0:
            rate *= self.rain_multiplier
        return float(np.clip(rate, 0.0002, 0.035))


def _canonical_team(team: str) -> str:
    low = team.strip().lower()
    if "red bull" in low and "racing bulls" not in low and "alphatauri" not in low and low != "rb":
        return "Red Bull Racing"
    if "alphatauri" in low or "racing bulls" in low or low in ("rb", "rb f1 team"):
        return "Racing Bulls"
    if "alfa romeo" in low or "sauber" in low or "kick" in low or "audi" in low:
        return "Kick Sauber"
    if "alpine" in low or "renault" in low:
        return "Alpine"
    if "aston" in low or "racing point" in low:
        return "Aston Martin"
    if "ferrari" in low:
        return "Ferrari"
    if "mercedes" in low:
        return "Mercedes"
    if "mclaren" in low:
        return "McLaren"
    if "williams" in low:
        return "Williams"
    if "haas" in low:
        return "Haas F1 Team"
    return team.strip() or "Unknown"


def _estimate_sc_given_dnf(train_races: list[RaceData]) -> float:
    n_ret = 0
    n_sc_near = 0
    for race in train_races:
        if race.spec.year > 2024 or race.total_laps < 10 or not race.laps:
            continue
        leader_ts: dict[int, float] = {}
        max_lap_by_drv: dict[int, int] = {}
        for lp in race.laps:
            prev_ts = leader_ts.get(lp.lap_number)
            if prev_ts is None or lp.finish_ts < prev_ts:
                leader_ts[lp.lap_number] = lp.finish_ts
            prev_ml = max_lap_by_drv.get(lp.driver_number, 0)
            if lp.lap_number > prev_ml:
                max_lap_by_drv[lp.driver_number] = lp.lap_number
        sc_start_laps: list[int] = []
        for iv in race.neutralized:
            if iv.kind not in ("SC", "VSC"):
                continue
            s_lap = min(
                (ln for ln, ts in leader_ts.items() if ts >= iv.start_ts),
                default=1,
            )
            sc_start_laps.append(s_lap)
        for max_ln in max_lap_by_drv.values():
            if 2 <= max_ln <= race.total_laps - 3:
                n_ret += 1
                if any(0 <= (sl - max_ln) <= 2 for sl in sc_start_laps):
                    n_sc_near += 1
    prior_n = 12.0
    prior_mean = 0.35
    emp = (n_sc_near + prior_n * prior_mean) / (n_ret + prior_n)
    return float(np.clip(emp, 0.15, 0.65))


def _estimate_weather_markov(train_races: list[RaceData]) -> tuple[float, float, list[list[float]]]:
    d2r_num, d2r_den = 0, 0
    r2d_num, r2d_den = 0, 0
    # 3-state transitions: 0=DRY, 1=DAMP_CROSSOVER, 2=WET
    trans_counts = np.zeros((3, 3), dtype=float)
    prior_matrix = np.array(
        [
            [0.996, 0.003, 0.001],
            [0.140, 0.780, 0.080],
            [0.015, 0.095, 0.890],
        ],
        dtype=float,
    )
    prior_strength = np.array([250.0, 25.0, 40.0], dtype=float)

    for race in train_races:
        if race.spec.year > 2024 or not race.laps:
            continue
        rain_by_lap: dict[int, int] = {}
        wet_car_cnt: dict[int, list[int]] = {}
        for lp in race.laps:
            if lp.rainfall > 0:
                rain_by_lap[lp.lap_number] = 1
            else:
                rain_by_lap.setdefault(lp.lap_number, 0)
            pair = wet_car_cnt.setdefault(lp.lap_number, [0, 0])
            pair[1] += 1
            if lp.compound.upper() in ("INTERMEDIATE", "WET"):
                pair[0] += 1

        laps_sorted = sorted(rain_by_lap)
        state_by_lap: list[int] = []
        since_rain = 99
        for ln in laps_sorted:
            r = rain_by_lap[ln]
            w_n, tot_n = wet_car_cnt.get(ln, (0, 1))
            w_frac = w_n / max(tot_n, 1)
            if r > 0:
                since_rain = 0
            else:
                since_rain += 1
            if r > 0 or w_frac >= 0.70:
                st = 2
            elif w_frac >= 0.08 or since_rain <= 4:
                st = 1
            else:
                st = 0
            state_by_lap.append(st)

        for idx in range(len(laps_sorted) - 1):
            cur_r = rain_by_lap[laps_sorted[idx]]
            nxt_r = rain_by_lap[laps_sorted[idx + 1]]
            if cur_r == 0:
                d2r_den += 1
                if nxt_r == 1:
                    d2r_num += 1
            else:
                r2d_den += 1
                if nxt_r == 0:
                    r2d_num += 1
            trans_counts[state_by_lap[idx], state_by_lap[idx + 1]] += 1.0

    # Shrink conservatively toward low prior dry->rain and moderate rain->dry clearing rates.
    d2r = (d2r_num + 0.5) / max(d2r_den + 250.0, 1.0)
    r2d = (r2d_num + 1.0) / max(r2d_den + 35.0, 1.0)
    mat_out: list[list[float]] = []
    for i in range(3):
        row = trans_counts[i] + prior_strength[i] * prior_matrix[i]
        row = row / max(float(np.sum(row)), 1e-12)
        mat_out.append([round(float(v), 5) for v in row])
    return float(np.clip(d2r, 0.0005, 0.04)), float(np.clip(r2d, 0.01, 0.12)), mat_out


def _estimate_circuit_viable_laps(
    train_races: list[RaceData],
) -> tuple[dict[str, list[float]], list[float]]:
    """Empirical-Bayes durable dry stint lengths (p85) per circuit & compound."""
    base_defaults = [22.0, 32.0, 42.0]
    comp_idx = {"SOFT": 0, "MEDIUM": 1, "HARD": 2}
    glob_stints: list[list[float]] = [[], [], []]
    circ_stints: dict[str, list[list[float]]] = {}

    for race in train_races:
        if race.spec.year > 2024 or not race.laps:
            continue
        by_stint: dict[tuple[int, int], tuple[str, int, int]] = {}
        for lp in race.laps:
            cu = lp.compound.upper()
            if cu not in comp_idx or lp.is_neutralized:
                continue
            key = (lp.driver_number, lp.stint_number)
            prev = by_stint.get(key)
            age = max(int(lp.tyre_age), 0)
            if prev is None:
                by_stint[key] = (cu, age, age)
            else:
                by_stint[key] = (prev[0], min(prev[1], age), max(prev[2], age))
        cs_lists = circ_stints.setdefault(race.circuit, [[], [], []])
        for cu, a_lo, a_hi in by_stint.values():
            stint_end_age = float(a_hi)
            if (a_hi - a_lo) >= 6 and 6.0 <= stint_end_age <= 58.0:
                ci = comp_idx[cu]
                glob_stints[ci].append(stint_end_age)
                cs_lists[ci].append(stint_end_age)

    glob_out = [
        round(
            float(np.clip(np.percentile(glob_stints[i], 85), 14.0, 50.0))
            if len(glob_stints[i]) >= 10
            else base_defaults[i],
            2,
        )
        for i in range(3)
    ]
    circ_out: dict[str, list[float]] = {}
    shrink_n = 8.0
    for circ, lists in sorted(circ_stints.items()):
        vals: list[float] = []
        for i in range(3):
            g_val = glob_out[i]
            arr = lists[i]
            if len(arr) >= 3:
                emp = float(np.percentile(arr, 88))
                blended = (len(arr) * emp + shrink_n * g_val) / (len(arr) + shrink_n)
            else:
                blended = g_val
            vals.append(round(float(np.clip(blended, 14.0, 52.0)), 2))
        # Enforce monotone ordering SOFT <= MEDIUM <= HARD
        vals[1] = max(vals[1], vals[0] + 2.0)
        vals[2] = max(vals[2], vals[1] + 2.0)
        circ_out[circ] = [round(v, 2) for v in vals]
    return circ_out, glob_out


def fit_dnf_hazard_bundle(
    train_races: list[RaceData],
    *,
    hist_dir: Path | None = DEFAULT_HIST_DIR,
    min_hist_year: int = 2022,
    max_hist_year: int = 2024,
) -> DNFHazardModelBundle:
    """Fit empirical-Bayes per-lap DNF hazard & SC/weather coupling strictly on <= 2024 data."""
    hist_summaries: list[HistoricalRaceSummary] = (
        load_historical_results(hist_dir) if hist_dir is not None and hist_dir.is_dir() else []
    )
    filtered_hist = [
        h for h in hist_summaries if min_hist_year <= h.year <= min(max_hist_year, 2024)
    ]

    tot_dnfs = 0.0
    tot_laps = 0.0
    circ_stats: dict[str, list[float]] = {}
    team_stats: dict[str, list[float]] = {}
    n_starts = 0

    if filtered_hist:
        for hr in filtered_hist:
            c_pair = circ_stats.setdefault(hr.circuit, [0.0, 0.0])
            for res in hr.results:
                n_starts += 1
                is_dnf = 1.0 if res.dnf_category in ("MECHANICAL", "ACCIDENT", "OTHER") else 0.0
                car_laps = float(max(res.laps_completed, 1))
                tot_dnfs += is_dnf
                tot_laps += car_laps
                c_pair[0] += is_dnf
                c_pair[1] += car_laps
                canon = _canonical_team(res.team_name)
                t_pair = team_stats.setdefault(canon, [0.0, 0.0])
                t_pair[0] += is_dnf
                t_pair[1] += car_laps
    else:
        for race in train_races:
            if race.spec.year > 2024 or not race.laps:
                continue
            max_lap_by_drv: dict[int, tuple[int, str]] = {}
            for lp in race.laps:
                prev = max_lap_by_drv.get(lp.driver_number)
                if prev is None or lp.lap_number > prev[0]:
                    max_lap_by_drv[lp.driver_number] = (lp.lap_number, lp.team_name)
            c_pair = circ_stats.setdefault(race.circuit, [0.0, 0.0])
            for max_ln, team in max_lap_by_drv.values():
                n_starts += 1
                is_dnf = 1.0 if max_ln <= race.total_laps - 3 else 0.0
                car_laps = float(max(max_ln, 1))
                tot_dnfs += is_dnf
                tot_laps += car_laps
                c_pair[0] += is_dnf
                c_pair[1] += car_laps
                canon = _canonical_team(team)
                t_pair = team_stats.setdefault(canon, [0.0, 0.0])
                t_pair[0] += is_dnf
                t_pair[1] += car_laps

    global_rate = float(np.clip((tot_dnfs + 2.5) / max(tot_laps + 1000.0, 1.0), 0.0005, 0.015))
    shrink_c = 800.0
    shrink_t = 1000.0
    circuit_rates = {
        c: float(np.clip((dnfs + shrink_c * global_rate) / (laps + shrink_c), 0.0005, 0.02))
        for c, (dnfs, laps) in circ_stats.items()
    }
    team_rates = {
        t: float(np.clip((dnfs + shrink_t * global_rate) / (laps + shrink_t), 0.0005, 0.02))
        for t, (dnfs, laps) in team_stats.items()
    }
    # Map common raw team aliases onto canonical smoothed rates too.
    for race in train_races:
        if race.spec.year > 2024:
            continue
        for lp in race.laps:
            canon = _canonical_team(lp.team_name)
            if canon in team_rates and lp.team_name not in team_rates:
                team_rates[lp.team_name] = team_rates[canon]

    p_sc_dnf = _estimate_sc_given_dnf(train_races)
    d2r, r2d, wet_mat = _estimate_weather_markov(train_races)
    circ_viable, glob_viable = _estimate_circuit_viable_laps(train_races)
    return DNFHazardModelBundle(
        global_dnf_per_lap=round(global_rate, 6),
        circuit_dnf_rates={k: round(v, 6) for k, v in sorted(circuit_rates.items())},
        team_dnf_rates={k: round(v, 6) for k, v in sorted(team_rates.items())},
        p_sc_given_dnf=round(p_sc_dnf, 4),
        weather_dry_to_rain_rate=round(d2r, 5),
        weather_rain_to_dry_rate=round(r2d, 5),
        wet_trans_matrix=wet_mat,
        circuit_viable_laps=circ_viable,
        global_viable_laps=glob_viable,
        train_years=(min_hist_year, max_hist_year),
        n_train_car_starts=n_starts,
    )
