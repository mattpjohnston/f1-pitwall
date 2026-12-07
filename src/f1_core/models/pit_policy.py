"""Multi-agent rival pit-trigger hazard and conditional next-compound policy models."""

from __future__ import annotations

import math
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal

import numpy as np
from pydantic import BaseModel, ConfigDict, Field, field_validator
from scipy.optimize import minimize, minimize_scalar
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.inspection import permutation_importance
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.model_selection import GroupKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits

from f1_core.core.types import DRY_COMPOUNDS, WET_COMPOUNDS, RaceData
from f1_core.ingest.manifest import resolve_race_dir
from f1_core.ingest.practice import compute_weekend_tyre_allocation
from f1_core.metrics import (
    brier_score,
    cluster_bootstrap_binary_diff,
    cluster_bootstrap_multiclass_diff,
    ece_score,
    log_loss_score,
    multiclass_loss_vectors,
)
from f1_core.models.pace_bayes import HierarchicalOnlineForecaster, PriorParams

DryCompound = Literal["SOFT", "MEDIUM", "HARD"]
DRY_COMPOUND_CLASSES: tuple[DryCompound, ...] = ("SOFT", "MEDIUM", "HARD")
_COMPOUND_TO_IDX: dict[str, int] = {comp: idx for idx, comp in enumerate(DRY_COMPOUND_CLASSES)}

TWO_COMPOUND_FINAL_STOP_LAPS = 25.0
DEFAULT_FIELD_HARD_PIT_SHARE = 0.5
DEFAULT_FIELD_MEDIUM_PIT_SHARE = 0.35
COMPOUND_VIABLE_LAPS: dict[str, float] = {
    "SOFT": 22.0,
    "MEDIUM": 32.0,
    "HARD": 42.0,
    "INTERMEDIATE": 26.0,
    "WET": 26.0,
}

SIMPLE_FEATURES: tuple[str, ...] = (
    "tyre_age",
    "lap_fraction",
    "comp_soft",
    "comp_hard",
    "stint_number",
    "used_two_dry_compounds",
)

OWN_CAR_FEATURES: tuple[str, ...] = (
    "tyre_age",
    "stint_lap",
    "stint_number",
    "lap_fraction",
    "laps_remaining",
    "comp_soft",
    "comp_medium",
    "comp_hard",
    "is_wet_compound",
    "used_two_dry_compounds",
    "m1_slope_mean",
    "pace_drop_last_3",
    "is_neutralized_now",
    "rainfall",
    "track_temp",
)

RELATIONAL_FEATURES: tuple[str, ...] = (
    "race_position",
    "gap_ahead_finish",
    "gap_ahead_delta",
    "stuck_in_traffic_laps",
    "gap_behind_prev_lap",
    "rival_ahead_pitted_recent",
    "rival_behind_pitted_recent",
    "teammate_pitted_recent",
    "field_same_comp_pit_frac",
    "rejoin_traffic_cars",
    "stops_completed",
    "projected_end_tyre_age",
    "viable_to_end_flag",
    "laps_over_viable",
    "undercut_threat",
    "gap_to_pit_loss_pack",
)

ALL_FEATURES: tuple[str, ...] = OWN_CAR_FEATURES + RELATIONAL_FEATURES

COMPOUND_BASELINE_FEATURES: tuple[str, ...] = (
    "comp_soft",
    "comp_medium",
    "comp_hard",
    "laps_remaining",
    "used_two_dry_compounds",
)

COMPOUND_FEATURES: tuple[str, ...] = (
    "comp_soft",
    "comp_medium",
    "comp_hard",
    "laps_remaining",
    "lap_fraction",
    "stint_number",
    "used_two_dry_compounds",
    "used_soft",
    "used_medium",
    "used_hard",
    "m1_slope_mean",
    "track_temp",
    "field_hard_pit_share",
    "field_medium_pit_share",
    "rem_new_soft",
    "rem_new_medium",
    "rem_new_hard",
)

_COMPOUND_BASELINE_IDX: tuple[int, ...] = tuple(
    COMPOUND_FEATURES.index(name) for name in COMPOUND_BASELINE_FEATURES
)


class PitPolicyFeatures(BaseModel):
    """Strictly causal car-lap features for pit-trigger hazard and next-compound choice."""

    model_config = ConfigDict(frozen=True, extra="forbid", allow_inf_nan=False)

    tyre_age: float = Field(ge=0.0, allow_inf_nan=False)
    stint_lap: float = Field(ge=0.0, allow_inf_nan=False)
    stint_number: float = Field(ge=1.0, allow_inf_nan=False)
    lap_fraction: float = Field(ge=0.0, le=1.0, allow_inf_nan=False)
    laps_remaining: float = Field(ge=0.0, allow_inf_nan=False)
    comp_soft: float = Field(ge=0.0, le=1.0, allow_inf_nan=False)
    comp_medium: float = Field(ge=0.0, le=1.0, allow_inf_nan=False)
    comp_hard: float = Field(ge=0.0, le=1.0, allow_inf_nan=False)
    is_wet_compound: float = Field(ge=0.0, le=1.0, allow_inf_nan=False)
    used_two_dry_compounds: float = Field(ge=0.0, le=1.0, allow_inf_nan=False)
    m1_slope_mean: float = Field(allow_inf_nan=False)
    pace_drop_last_3: float = Field(allow_inf_nan=False)
    is_neutralized_now: float = Field(ge=0.0, le=1.0, allow_inf_nan=False)
    rainfall: float = Field(ge=0.0, le=1.0, allow_inf_nan=False)
    track_temp: float = Field(allow_inf_nan=False)
    race_position: float = Field(ge=1.0, allow_inf_nan=False)
    gap_ahead_finish: float = Field(ge=0.0, allow_inf_nan=False)
    gap_ahead_delta: float = Field(allow_inf_nan=False)
    stuck_in_traffic_laps: float = Field(ge=0.0, allow_inf_nan=False)
    gap_behind_prev_lap: float = Field(ge=0.0, allow_inf_nan=False)
    rival_ahead_pitted_recent: float = Field(ge=0.0, le=1.0, allow_inf_nan=False)
    rival_behind_pitted_recent: float = Field(ge=0.0, le=1.0, allow_inf_nan=False)
    teammate_pitted_recent: float = Field(ge=0.0, le=1.0, allow_inf_nan=False)
    field_same_comp_pit_frac: float = Field(ge=0.0, le=1.0, allow_inf_nan=False)
    rejoin_traffic_cars: float = Field(ge=0.0, allow_inf_nan=False)
    used_soft: float = Field(ge=0.0, le=1.0, allow_inf_nan=False)
    used_medium: float = Field(ge=0.0, le=1.0, allow_inf_nan=False)
    used_hard: float = Field(ge=0.0, le=1.0, allow_inf_nan=False)
    field_hard_pit_share: float = Field(
        default=DEFAULT_FIELD_HARD_PIT_SHARE, ge=0.0, le=1.0, allow_inf_nan=False
    )
    field_medium_pit_share: float = Field(
        default=DEFAULT_FIELD_MEDIUM_PIT_SHARE, ge=0.0, le=1.0, allow_inf_nan=False
    )
    used_wet_compound_ever: float = Field(default=0.0, ge=0.0, le=1.0, allow_inf_nan=False)
    stops_completed: float = Field(default=0.0, ge=0.0, allow_inf_nan=False)
    projected_end_tyre_age: float = Field(default=20.0, ge=0.0, allow_inf_nan=False)
    viable_to_end_flag: float = Field(default=0.0, ge=0.0, le=1.0, allow_inf_nan=False)
    laps_over_viable: float = Field(default=0.0, ge=0.0, allow_inf_nan=False)
    undercut_threat: float = Field(default=0.0, ge=0.0, le=1.0, allow_inf_nan=False)
    gap_to_pit_loss_pack: float = Field(default=5.0, ge=0.0, allow_inf_nan=False)
    rem_new_soft: float = Field(default=1.0, ge=0.0, le=8.0, allow_inf_nan=False)
    rem_new_medium: float = Field(default=1.0, ge=0.0, le=4.0, allow_inf_nan=False)
    rem_new_hard: float = Field(default=1.0, ge=0.0, le=2.0, allow_inf_nan=False)

    def to_simple_array(self) -> np.ndarray:
        """Return feature vector ordered by SIMPLE_FEATURES."""
        return np.array(
            [
                self.tyre_age,
                self.lap_fraction,
                self.comp_soft,
                self.comp_hard,
                self.stint_number,
                self.used_two_dry_compounds,
            ],
            dtype=float,
        )

    def to_own_array(self) -> np.ndarray:
        """Return feature vector ordered by OWN_CAR_FEATURES."""
        return np.array(
            [
                self.tyre_age,
                self.stint_lap,
                self.stint_number,
                self.lap_fraction,
                self.laps_remaining,
                self.comp_soft,
                self.comp_medium,
                self.comp_hard,
                self.is_wet_compound,
                self.used_two_dry_compounds,
                self.m1_slope_mean,
                self.pace_drop_last_3,
                self.is_neutralized_now,
                self.rainfall,
                self.track_temp,
            ],
            dtype=float,
        )

    def to_full_array(self) -> np.ndarray:
        """Return feature vector ordered by ALL_FEATURES."""
        return np.array(
            [
                self.tyre_age,
                self.stint_lap,
                self.stint_number,
                self.lap_fraction,
                self.laps_remaining,
                self.comp_soft,
                self.comp_medium,
                self.comp_hard,
                self.is_wet_compound,
                self.used_two_dry_compounds,
                self.m1_slope_mean,
                self.pace_drop_last_3,
                self.is_neutralized_now,
                self.rainfall,
                self.track_temp,
                self.race_position,
                self.gap_ahead_finish,
                self.gap_ahead_delta,
                self.stuck_in_traffic_laps,
                self.gap_behind_prev_lap,
                self.rival_ahead_pitted_recent,
                self.rival_behind_pitted_recent,
                self.teammate_pitted_recent,
                self.field_same_comp_pit_frac,
                self.rejoin_traffic_cars,
                self.stops_completed,
                self.projected_end_tyre_age,
                self.viable_to_end_flag,
                self.laps_over_viable,
                self.undercut_threat,
                self.gap_to_pit_loss_pack,
            ],
            dtype=float,
        )

    def to_compound_array(self) -> np.ndarray:
        """Return feature vector ordered by COMPOUND_FEATURES."""
        return np.array(
            [
                self.comp_soft,
                self.comp_medium,
                self.comp_hard,
                self.laps_remaining,
                self.lap_fraction,
                self.stint_number,
                self.used_two_dry_compounds,
                self.used_soft,
                self.used_medium,
                self.used_hard,
                self.m1_slope_mean,
                self.track_temp,
                self.field_hard_pit_share,
                self.field_medium_pit_share,
                self.rem_new_soft,
                self.rem_new_medium,
                self.rem_new_hard,
            ],
            dtype=float,
        )

    def to_compound_baseline_array(self) -> np.ndarray:
        """Return feature vector ordered by COMPOUND_BASELINE_FEATURES."""
        return np.array(
            [
                self.comp_soft,
                self.comp_medium,
                self.comp_hard,
                self.laps_remaining,
                self.used_two_dry_compounds,
            ],
            dtype=float,
        )


class PitPolicyPrediction(BaseModel):
    """Validated pit-next-lap probability and conditional next-compound distribution."""

    model_config = ConfigDict(frozen=True, extra="forbid", allow_inf_nan=False)

    pit_next_lap_prob: float = Field(ge=0.0, le=1.0, allow_inf_nan=False)
    next_compound_probs: dict[str, float]
    recommended_next_compound: DryCompound

    @field_validator("next_compound_probs")
    @classmethod
    def _validate_compound_probs(cls, value: dict[str, float]) -> dict[str, float]:
        expected_keys = set(DRY_COMPOUND_CLASSES)
        if set(value.keys()) != expected_keys:
            raise ValueError(
                f"next_compound_probs must have exact keys {sorted(expected_keys)}, "
                f"got {sorted(value.keys())}"
            )
        total = 0.0
        for comp, prob in value.items():
            if not math.isfinite(prob) or not (0.0 <= prob <= 1.0):
                raise ValueError(
                    f"next_compound_probs[{comp!r}] must be finite and in [0.0, 1.0], got {prob}"
                )
            total += prob
        if abs(total - 1.0) > 1e-5:
            raise ValueError(f"next_compound_probs must sum to 1.0 within 1e-5, got {total:.8f}")
        return value


@dataclass(frozen=True)
class PitHazardRow:
    race_label: str
    split: str
    driver_code: str
    stint_key: str
    lap_number: int
    y_pits_next_lap: int
    simple_x: np.ndarray
    own_x: np.ndarray
    full_x: np.ndarray
    next_compound: str | None
    compound_x: np.ndarray
    features: PitPolicyFeatures


def build_pit_hazard_dataset(
    races: list[RaceData],
    priors: PriorParams,
    data_dir: Path | None = None,
) -> list[PitHazardRow]:
    """Extract strictly causal car-lap features predicting pit entry on lap t+1."""
    rows: list[PitHazardRow] = []

    for race in races:
        m1 = HierarchicalOnlineForecaster(priors, pooling_mode="team_adaptive")
        m1.reset(race.circuit)
        race_dir = resolve_race_dir(race.spec, data_dir) if data_dir is not None else None
        weekend_alloc = compute_weekend_tyre_allocation(race_dir)
        sorted_laps = sorted(race.laps, key=lambda x: (x.finish_ts, x.driver_number))
        by_dl = {(lp.driver_number, lp.lap_number): lp for lp in sorted_laps}
        pits_by_dl = {(p.driver_number, p.lap_number): p for p in race.pits}
        sorted_pits = sorted(race.pits, key=lambda p: (p.pit_ts, p.driver_number))
        pit_cursor = 0
        pit_lane_est = priors.pit_lane_median_by_circuit.get(
            race.circuit, priors.pit_lane_global_median
        )
        race_label = f"{race.spec.year}_{race.spec.circuit}"

        # Strictly causal running trackers updated ONLY as laps/pits finish (<= lp.finish_ts).
        dry_comps_used: dict[int, set[str]] = {}
        used_wet_drivers: set[int] = set()
        stuck_laps: dict[int, int] = {}
        last_durs: dict[int, dict[int, float]] = {}
        last_pit_lap: dict[int, int] = {}
        finishes_by_lap: dict[int, list[tuple[float, int]]] = {}
        start_comp_by_driver: dict[int, str] = {}
        pitted_drivers: set[int] = set()
        team_by_driver: dict[int, str] = {}
        counted_pit_stints: set[tuple[int, int]] = set()
        field_dry_pits_total = 0
        field_dry_pits_hard = 0
        field_dry_pits_medium = 0
        race_new_sets: dict[int, dict[str, int]] = {}
        seen_race_stints: set[tuple[int, int]] = set()

        for lp in sorted_laps:
            m1.observe(lp)
            dn = lp.driver_number
            team_by_driver[dn] = lp.team_name
            if (dn, lp.stint_number) not in seen_race_stints:
                seen_race_stints.add((dn, lp.stint_number))
                if lp.compound in DRY_COMPOUNDS and lp.tyre_age <= 1:
                    cnts = race_new_sets.setdefault(dn, {"SOFT": 0, "MEDIUM": 0, "HARD": 0})
                    cnts[lp.compound] += 1

            while pit_cursor < len(sorted_pits) and sorted_pits[pit_cursor].pit_ts <= lp.finish_ts:
                prec = sorted_pits[pit_cursor]
                pit_cursor += 1
                if prec.lap_number > last_pit_lap.get(prec.driver_number, -99):
                    last_pit_lap[prec.driver_number] = prec.lap_number
                pitted_drivers.add(prec.driver_number)

            if dn not in start_comp_by_driver and lp.stint_number == 1:
                start_comp_by_driver[dn] = lp.compound
            if lp.compound in DRY_COMPOUNDS:
                dry_comps_used.setdefault(dn, set()).add(lp.compound)
            elif lp.compound in WET_COMPOUNDS:
                used_wet_drivers.add(dn)
            if lp.is_pit_in and lp.lap_number > last_pit_lap.get(dn, -99):
                last_pit_lap[dn] = lp.lap_number
                pitted_drivers.add(dn)
            if lp.stint_number > 1 and (dn, lp.stint_number) not in counted_pit_stints:
                counted_pit_stints.add((dn, lp.stint_number))
                if lp.compound in DRY_COMPOUNDS:
                    field_dry_pits_total += 1
                    if lp.compound == "HARD":
                        field_dry_pits_hard += 1
                    elif lp.compound == "MEDIUM":
                        field_dry_pits_medium += 1

            if lp.gap_ahead_finish < 1.5 and not lp.is_pit_in and not lp.is_pit_out:
                stuck_laps[dn] = stuck_laps.get(dn, 0) + 1
            else:
                stuck_laps[dn] = 0

            last_durs.setdefault(dn, {})[lp.lap_number] = lp.lap_duration
            finishes_by_lap.setdefault(lp.lap_number, []).append((lp.finish_ts, dn))

            # Skip lap < 3, last 2 laps, or laps where car already pitted on lap t.
            if lp.lap_number < 3 or lp.lap_number >= race.total_laps - 1 or lp.is_pit_in:
                continue

            next_lp = by_dl.get((dn, lp.lap_number + 1))
            if next_lp is None:
                continue
            y_target = 1 if next_lp.is_pit_in else 0

            next_compound: str | None = None
            if y_target == 1:
                pit_rec = pits_by_dl.get((dn, next_lp.lap_number))
                if pit_rec is not None and pit_rec.compound_after != "UNKNOWN":
                    if pit_rec.compound_after in DRY_COMPOUNDS:
                        next_compound = pit_rec.compound_after
                else:
                    out_lp = by_dl.get((dn, lp.lap_number + 2))
                    if out_lp is not None and out_lp.compound in DRY_COMPOUNDS:
                        next_compound = out_lp.compound

            post = m1.posterior(dn)
            m1_slope = float(post[0][1]) if post is not None else 0.06
            d_map = last_durs[dn]
            p3 = d_map.get(lp.lap_number - 3)
            pace_drop_3 = (
                float(np.clip(lp.lap_duration - p3, -4.0, 6.0))
                if p3 is not None and lp.stint_lap >= 4
                else 0.0
            )
            used_set = dry_comps_used.get(dn, set())
            used_two = 1.0 if len(used_set) >= 2 else 0.0
            used_soft = 1.0 if "SOFT" in used_set else 0.0
            used_medium = 1.0 if "MEDIUM" in used_set else 0.0
            used_hard = 1.0 if "HARD" in used_set else 0.0

            if field_dry_pits_total > 0:
                field_hard_share = float(field_dry_pits_hard / field_dry_pits_total)
                field_medium_share = float(field_dry_pits_medium / field_dry_pits_total)
            else:
                field_hard_share = DEFAULT_FIELD_HARD_PIT_SHARE
                field_medium_share = DEFAULT_FIELD_MEDIUM_PIT_SHARE

            # Strictly causal gap behind from lap t-1 and pre-pit neighbor order from lap t-2.
            prev_order = sorted(finishes_by_lap.get(lp.lap_number - 1, []))
            gap_behind_prev = 15.0
            for idx, (pts, odn) in enumerate(prev_order):
                if odn == dn:
                    if idx + 1 < len(prev_order):
                        behind_ts, _ = prev_order[idx + 1]
                        gap_behind_prev = float(min(max(behind_ts - pts, 0.0), 15.0))
                    break

            pre_order = sorted(finishes_by_lap.get(lp.lap_number - 2, [])) or prev_order
            rival_ahead_pitted = 0.0
            rival_behind_pitted = 0.0
            for idx, (pts, odn) in enumerate(pre_order):
                if odn != dn:
                    continue
                if idx > 0:
                    _, ahead_dn = pre_order[idx - 1]
                    if lp.lap_number - last_pit_lap.get(ahead_dn, -99) <= 1:
                        rival_ahead_pitted = 1.0
                for j in range(idx + 1, len(pre_order)):
                    b_ts, b_dn = pre_order[j]
                    if b_ts - pts > 4.5:
                        break
                    if lp.lap_number - last_pit_lap.get(b_dn, -99) <= 1:
                        rival_behind_pitted = 1.0
                        break
                break

            # Teammate pitted on lap t or t-1 (strictly causal <= lp.finish_ts).
            tm_pitted = 0.0
            for odn, oteam in team_by_driver.items():
                if (
                    odn != dn
                    and oteam == lp.team_name
                    and lp.lap_number - last_pit_lap.get(odn, -99) <= 1
                ):
                    tm_pitted = 1.0
                    break

            # Fraction of other cars on same starting compound that have pitted so far.
            same_comp_others = [
                odn for odn, c in start_comp_by_driver.items() if odn != dn and c == lp.compound
            ]
            if same_comp_others:
                field_pit_frac = float(
                    sum(1 for odn in same_comp_others if odn in pitted_drivers)
                    / len(same_comp_others)
                )
            else:
                field_pit_frac = 0.0

            # Rejoin traffic density estimated causally from lap t-1 crossing spacing.
            rejoin_cars = 0
            min_pack_dist = 20.0
            my_prev = by_dl.get((dn, lp.lap_number - 1))
            if my_prev is not None:
                for b_ts, b_dn in prev_order:
                    if b_dn == dn:
                        continue
                    g = b_ts - my_prev.finish_ts
                    if (pit_lane_est - 3.0) <= g <= (pit_lane_est + 2.5):
                        rejoin_cars += 1
                    min_pack_dist = min(min_pack_dist, abs(g - pit_lane_est))

            comp_soft = 1.0 if lp.compound == "SOFT" else 0.0
            comp_med = 1.0 if lp.compound == "MEDIUM" else 0.0
            comp_hard = 1.0 if lp.compound == "HARD" else 0.0
            is_wet = 1.0 if lp.compound in ("INTERMEDIATE", "WET") else 0.0
            lap_frac = float(np.clip(lp.lap_number / float(max(race.total_laps, 1)), 0.0, 1.0))
            laps_rem = float(max(race.total_laps - lp.lap_number, 0))
            t_age = float(max(lp.tyre_age, 0))
            proj_end_age = t_age + laps_rem
            viable_ceil = COMPOUND_VIABLE_LAPS.get(lp.compound, 32.0)
            viable_flag = (
                1.0 if ((used_two > 0.5 or is_wet > 0.5) and proj_end_age <= viable_ceil) else 0.0
            )
            over_viable = float(max(0.0, proj_end_age - viable_ceil))
            u_threat = (
                1.0
                if (
                    (gap_behind_prev <= 3.0 and rival_behind_pitted > 0.5)
                    or (gap_behind_prev <= 2.2 and t_age >= 12.0)
                )
                else 0.0
            )
            alloc_pre = weekend_alloc.get(dn, {"SOFT": 2, "MEDIUM": 2, "HARD": 2})
            r_used = race_new_sets.get(dn, {"SOFT": 0, "MEDIUM": 0, "HARD": 0})
            rem_s = float(max(0, min(8, alloc_pre.get("SOFT", 2) - r_used.get("SOFT", 0))))
            rem_m = float(max(0, min(4, alloc_pre.get("MEDIUM", 2) - r_used.get("MEDIUM", 0))))
            rem_h = float(max(0, min(2, alloc_pre.get("HARD", 2) - r_used.get("HARD", 0))))

            features = PitPolicyFeatures(
                tyre_age=t_age,
                stint_lap=float(max(lp.stint_lap, 0)),
                stint_number=float(max(lp.stint_number, 1)),
                lap_fraction=lap_frac,
                laps_remaining=laps_rem,
                comp_soft=comp_soft,
                comp_medium=comp_med,
                comp_hard=comp_hard,
                is_wet_compound=is_wet,
                used_two_dry_compounds=used_two,
                m1_slope_mean=m1_slope,
                pace_drop_last_3=pace_drop_3,
                is_neutralized_now=1.0 if lp.is_neutralized else 0.0,
                rainfall=float(np.clip(lp.rainfall, 0.0, 1.0)),
                track_temp=float(lp.track_temp),
                race_position=float(max(lp.race_position_finish, 1)),
                gap_ahead_finish=max(0.0, float(lp.gap_ahead_finish)),
                gap_ahead_delta=float(lp.gap_ahead_finish - lp.gap_ahead_start),
                stuck_in_traffic_laps=float(min(stuck_laps.get(dn, 0), 15)),
                gap_behind_prev_lap=gap_behind_prev,
                rival_ahead_pitted_recent=rival_ahead_pitted,
                rival_behind_pitted_recent=rival_behind_pitted,
                teammate_pitted_recent=tm_pitted,
                field_same_comp_pit_frac=field_pit_frac,
                rejoin_traffic_cars=float(min(rejoin_cars, 5)),
                used_soft=used_soft,
                used_medium=used_medium,
                used_hard=used_hard,
                field_hard_pit_share=field_hard_share,
                field_medium_pit_share=field_medium_share,
                used_wet_compound_ever=1.0 if dn in used_wet_drivers else 0.0,
                stops_completed=float(max(lp.stint_number - 1, 0)),
                projected_end_tyre_age=proj_end_age,
                viable_to_end_flag=viable_flag,
                laps_over_viable=over_viable,
                undercut_threat=u_threat,
                gap_to_pit_loss_pack=float(np.clip(min_pack_dist, 0.0, 20.0)),
                rem_new_soft=rem_s,
                rem_new_medium=rem_m,
                rem_new_hard=rem_h,
            )

            rows.append(
                PitHazardRow(
                    race_label=race_label,
                    split=race.spec.split,
                    driver_code=lp.driver_code,
                    stint_key=f"{race.spec.session_key}_{dn}_{lp.stint_number}",
                    lap_number=lp.lap_number,
                    y_pits_next_lap=y_target,
                    simple_x=features.to_simple_array(),
                    own_x=features.to_own_array(),
                    full_x=features.to_full_array(),
                    next_compound=next_compound,
                    compound_x=features.to_compound_array(),
                    features=features,
                )
            )

    return rows


def _align_compound_proba(
    raw_proba: np.ndarray,
    classes: np.ndarray,
) -> np.ndarray:
    """Align classifier probabilities to fixed (SOFT, MEDIUM, HARD) column order."""
    n_rows = int(raw_proba.shape[0])
    aligned = np.zeros((n_rows, len(DRY_COMPOUND_CLASSES)), dtype=float)
    for col_idx, cls_label in enumerate(classes):
        aligned[:, int(cls_label)] = raw_proba[:, col_idx]
    aligned = np.clip(aligned, 0.0, 1.0)
    row_sums = aligned.sum(axis=1, keepdims=True)
    valid = row_sums[:, 0] > 0.0
    aligned[valid] = aligned[valid] / row_sums[valid]
    aligned[~valid] = 1.0 / float(len(DRY_COMPOUND_CLASSES))
    return aligned


def _apply_two_compound_rule(
    probs: dict[str, float],
    features: PitPolicyFeatures,
) -> dict[str, float]:
    """Enforce FIA dry two-compound rule when pitting late in dry conditions."""
    if (
        features.used_two_dry_compounds > 0.0
        or features.used_wet_compound_ever > 0.0
        or features.laps_remaining > TWO_COMPOUND_FINAL_STOP_LAPS
        or features.is_wet_compound > 0.0
        or features.rainfall > 0.0
    ):
        return probs

    current_dry: DryCompound | None = None
    if features.comp_soft >= 0.5 and features.comp_medium < 0.5 and features.comp_hard < 0.5:
        current_dry = "SOFT"
    elif features.comp_medium >= 0.5 and features.comp_soft < 0.5 and features.comp_hard < 0.5:
        current_dry = "MEDIUM"
    elif features.comp_hard >= 0.5 and features.comp_soft < 0.5 and features.comp_medium < 0.5:
        current_dry = "HARD"

    if current_dry is None:
        return probs

    other_mass = sum(p for comp, p in probs.items() if comp != current_dry)
    if other_mass <= 0.0:
        return probs

    return {
        comp: (0.0 if comp == current_dry else float(prob / other_mass))
        for comp, prob in probs.items()
    }


def _fit_pit_hazard_models(
    train_rows: list[PitHazardRow],
    row_weights: np.ndarray | None = None,
) -> tuple[Pipeline, HistGradientBoostingClassifier, HistGradientBoostingClassifier, float]:
    if not train_rows:
        raise ValueError("train_rows must not be empty")
    y_tr = np.array([r.y_pits_next_lap for r in train_rows], dtype=int)
    if np.unique(y_tr).size < 2:
        raise ValueError("train_rows must contain both pit and non-pit outcomes")

    x_tr_simple = np.vstack([r.simple_x for r in train_rows])
    x_tr_own = np.vstack([r.own_x for r in train_rows])
    x_tr_full = np.vstack([r.full_x for r in train_rows])

    pb0 = Pipeline(
        [
            ("scale", StandardScaler()),
            ("clf", LogisticRegression(C=1.0, max_iter=500)),
        ]
    )
    if row_weights is not None:
        pb0.fit(x_tr_simple, y_tr, clf__sample_weight=row_weights)
    else:
        pb0.fit(x_tr_simple, y_tr)

    pit_min_leaf = min(40, max(5, len(y_tr) // 10))
    pm1 = HistGradientBoostingClassifier(
        max_depth=4,
        min_samples_leaf=pit_min_leaf,
        learning_rate=0.04,
        max_iter=120,
        l2_regularization=3.0,
        random_state=42,
    )
    pm1.fit(x_tr_own, y_tr, sample_weight=row_weights)

    pm2 = HistGradientBoostingClassifier(
        max_depth=4,
        min_samples_leaf=pit_min_leaf,
        learning_rate=0.04,
        max_iter=120,
        l2_regularization=3.0,
        random_state=42,
    )
    pm2.fit(x_tr_full, y_tr, sample_weight=row_weights)

    return pb0, pm1, pm2, float(np.mean(y_tr))


def _filter_dry_pit_rows(rows: list[PitHazardRow]) -> list[PitHazardRow]:
    return [
        r
        for r in rows
        if r.y_pits_next_lap == 1
        and r.next_compound is not None
        and r.next_compound in DRY_COMPOUNDS
    ]


def _fit_compound_models(
    train_rows: list[PitHazardRow],
    label_weights: dict[str, float] | None = None,
) -> tuple[Pipeline, HistGradientBoostingClassifier, dict[str, float]]:
    dry_pits = _filter_dry_pit_rows(train_rows)
    if not dry_pits:
        raise ValueError("train_rows must contain dry pit-stop rows with valid next_compound")

    y_comp = np.array([_COMPOUND_TO_IDX[str(r.next_compound)] for r in dry_pits], dtype=int)
    if np.unique(y_comp).size < 2:
        raise ValueError("dry pit-stop training rows must contain at least 2 distinct compounds")

    x_comp = np.vstack([r.compound_x for r in dry_pits])
    x_comp_base = x_comp[:, _COMPOUND_BASELINE_IDX]
    cw = (
        np.array([label_weights.get(r.race_label, 1.0) for r in dry_pits], dtype=float)
        if label_weights is not None
        else None
    )

    cb0 = Pipeline(
        [
            ("scale", StandardScaler()),
            ("clf", LogisticRegression(C=1.0, max_iter=500)),
        ]
    )
    if cw is not None:
        cb0.fit(x_comp_base, y_comp, clf__sample_weight=cw)
    else:
        cb0.fit(x_comp_base, y_comp)

    comp_min_leaf = min(15, max(2, len(y_comp) // 10))
    cm1 = HistGradientBoostingClassifier(
        max_depth=3,
        min_samples_leaf=comp_min_leaf,
        learning_rate=0.04,
        max_iter=100,
        l2_regularization=4.0,
        random_state=42,
    )
    cm1.fit(x_comp, y_comp, sample_weight=cw)

    total = float(len(y_comp))
    priors_map: dict[str, float] = {
        comp: float(np.sum(y_comp == idx) / total) for idx, comp in enumerate(DRY_COMPOUND_CLASSES)
    }
    return cb0, cm1, priors_map


def _apply_platt_scaling(probs: np.ndarray, scale: float, bias: float) -> np.ndarray:
    """Apply 2-parameter logit calibration to binary probabilities."""
    p_clip = np.clip(probs, 1e-6, 1.0 - 1e-6)
    logits = np.log(p_clip / (1.0 - p_clip))
    z = np.clip(scale * logits + bias, -30.0, 30.0)
    return np.asarray(1.0 / (1.0 + np.exp(-z)), dtype=float)


def _apply_temperature_scaling(probs: np.ndarray, temperature: float) -> np.ndarray:
    """Apply scalar temperature scaling to multi-class probabilities."""
    temp = max(float(temperature), 1e-3)
    log_p = np.log(np.clip(probs, 1e-9, 1.0)) / temp
    log_p = log_p - np.max(log_p, axis=1, keepdims=True)
    exp_p = np.exp(log_p)
    row_sums = np.sum(exp_p, axis=1, keepdims=True)
    return np.asarray(exp_p / np.maximum(row_sums, 1e-12), dtype=float)


def _fit_pit_platt_calibrator(
    train_rows: list[PitHazardRow],
    *,
    use_own_only: bool = False,
) -> tuple[float, float]:
    """Fit grouped out-of-fold Platt (scale, bias) strictly on training races."""
    groups = np.array([r.race_label for r in train_rows])
    unique_races = np.unique(groups)
    y_tr = np.array([r.y_pits_next_lap for r in train_rows], dtype=int)
    if unique_races.size < 3 or int(np.sum(y_tr)) < 20:
        return (1.0, 0.0)

    x_tr = np.vstack([r.own_x if use_own_only else r.full_x for r in train_rows])
    n_splits = min(5, int(unique_races.size))
    gkf = GroupKFold(n_splits=n_splits)
    oof_probs = np.empty(len(y_tr), dtype=float)
    valid_mask = np.zeros(len(y_tr), dtype=bool)
    pit_min_leaf = min(40, max(5, len(y_tr) // 10))

    for tr_idx, va_idx in gkf.split(x_tr, y_tr, groups):
        if np.unique(y_tr[tr_idx]).size < 2:
            continue
        fold_clf = HistGradientBoostingClassifier(
            max_depth=4,
            min_samples_leaf=pit_min_leaf,
            learning_rate=0.04,
            max_iter=120,
            l2_regularization=3.0,
            random_state=42,
        )
        fold_clf.fit(x_tr[tr_idx], y_tr[tr_idx])
        oof_probs[va_idx] = fold_clf.predict_proba(x_tr[va_idx])[:, 1]
        valid_mask[va_idx] = True

    if int(np.sum(valid_mask)) < 50 or np.unique(y_tr[valid_mask]).size < 2:
        return (1.0, 0.0)

    y_oof = y_tr[valid_mask].astype(float)
    p_oof = np.clip(oof_probs[valid_mask], 1e-6, 1.0 - 1e-6)
    z_oof = np.log(p_oof / (1.0 - p_oof))

    def _nll(params: np.ndarray) -> float:
        z = np.clip(float(params[0]) * z_oof + float(params[1]), -30.0, 30.0)
        p = np.clip(1.0 / (1.0 + np.exp(-z)), 1e-6, 1.0 - 1e-6)
        return float(-np.mean(y_oof * np.log(p) + (1.0 - y_oof) * np.log(1.0 - p)))

    opt = minimize(_nll, x0=np.array([1.0, 0.0], dtype=float), method="BFGS")
    scale = float(np.clip(opt.x[0], 0.25, 3.0))
    bias = float(np.clip(opt.x[1], -3.0, 3.0))
    return (scale, bias)


def _fit_compound_temperature_calibrator(
    train_rows: list[PitHazardRow],
    *,
    use_baseline: bool = False,
) -> float:
    """Fit grouped out-of-fold scalar temperature strictly on dry pit training rows."""
    dry_pits = _filter_dry_pit_rows(train_rows)
    if len(dry_pits) < 30:
        return 1.0
    groups = np.array([r.race_label for r in dry_pits])
    unique_races = np.unique(groups)
    if unique_races.size < 3:
        return 1.0

    y_comp = np.array([_COMPOUND_TO_IDX[str(r.next_compound)] for r in dry_pits], dtype=int)
    if np.unique(y_comp).size < 2:
        return 1.0

    x_comp = np.vstack([r.compound_x for r in dry_pits])
    if use_baseline:
        x_comp = x_comp[:, _COMPOUND_BASELINE_IDX]
    n_splits = min(5, int(unique_races.size))
    gkf = GroupKFold(n_splits=n_splits)
    oof_probs = np.empty((len(y_comp), len(DRY_COMPOUND_CLASSES)), dtype=float)
    valid_mask = np.zeros(len(y_comp), dtype=bool)
    comp_min_leaf = min(15, max(2, len(y_comp) // 10))

    for tr_idx, va_idx in gkf.split(x_comp, y_comp, groups):
        if np.unique(y_comp[tr_idx]).size < 2:
            continue
        if use_baseline:
            fold_clf = Pipeline(
                [
                    ("scale", StandardScaler()),
                    ("clf", LogisticRegression(C=1.0, max_iter=500)),
                ]
            )
            fold_clf.fit(x_comp[tr_idx], y_comp[tr_idx])
            raw_va = np.asarray(fold_clf.predict_proba(x_comp[va_idx]), dtype=float)
            fold_classes = np.asarray(fold_clf.named_steps["clf"].classes_, dtype=int)
        else:
            fold_clf_gb = HistGradientBoostingClassifier(
                max_depth=3,
                min_samples_leaf=comp_min_leaf,
                learning_rate=0.04,
                max_iter=100,
                l2_regularization=4.0,
                random_state=42,
            )
            fold_clf_gb.fit(x_comp[tr_idx], y_comp[tr_idx])
            raw_va = np.asarray(fold_clf_gb.predict_proba(x_comp[va_idx]), dtype=float)
            fold_classes = np.asarray(fold_clf_gb.classes_, dtype=int)
        oof_probs[va_idx] = _align_compound_proba(raw_va, fold_classes)
        valid_mask[va_idx] = True

    if int(np.sum(valid_mask)) < 20:
        return 1.0

    y_oof = y_comp[valid_mask]
    p_oof = oof_probs[valid_mask]

    def _mc_nll(temp: float) -> float:
        scaled = _apply_temperature_scaling(p_oof, temp)
        ll_vec, _ = multiclass_loss_vectors(y_oof, scaled)
        return float(np.mean(ll_vec))

    opt = minimize_scalar(_mc_nll, bounds=(0.5, 4.0), method="bounded")
    return float(np.clip(float(opt.x), 0.5, 4.0))


@dataclass(frozen=True)
class PitPolicyBundle:
    """Unified pit-trigger hazard and conditional next-compound choice model bundle."""

    pit_baseline: Pipeline
    pit_own_model: HistGradientBoostingClassifier
    pit_model: HistGradientBoostingClassifier
    compound_baseline: Pipeline
    compound_model: HistGradientBoostingClassifier
    train_pit_rate: float
    train_compound_priors: dict[str, float]
    pit_logit_scale: float = 1.0
    pit_logit_bias: float = 0.0
    pit_own_logit_scale: float = 1.0
    pit_own_logit_bias: float = 0.0
    compound_temperature: float = 1.0
    compound_baseline_temperature: float = 1.0
    pit_cb_model: Any | None = None
    pit_cb_logit_scale: float = 1.0
    pit_cb_logit_bias: float = 0.0
    pit_cb_weight: float = 0.0
    pit_xgb_model: Any | None = None
    pit_xgb_logit_scale: float = 1.0
    pit_xgb_logit_bias: float = 0.0
    pit_xgb_weight: float = 0.0
    compound_cb_model: Any | None = None
    compound_cb_temperature: float = 1.0
    compound_cb_weight: float = 0.0
    compound_xgb_model: Any | None = None
    compound_xgb_temperature: float = 1.0
    compound_xgb_weight: float = 0.0

    @classmethod
    def fit(
        cls,
        train_rows: list[PitHazardRow],
        label_weights: dict[str, float] | None = None,
        pit_cb_weight: float = 0.0,
        compound_cb_weight: float = 0.0,
        pit_xgb_weight: float = 0.0,
        compound_xgb_weight: float = 0.0,
    ) -> PitPolicyBundle:
        """Fit pit-trigger hazard, next-compound models, and grouped OOF calibrators."""
        row_weights = (
            np.array([label_weights.get(r.race_label, 1.0) for r in train_rows], dtype=float)
            if label_weights is not None
            else None
        )
        pb0, pm1, pm2, pit_rate = _fit_pit_hazard_models(train_rows, row_weights=row_weights)
        cb0, cm1, comp_priors = _fit_compound_models(train_rows, label_weights=label_weights)
        pit_scale, pit_bias = _fit_pit_platt_calibrator(train_rows, use_own_only=False)
        pit_own_scale, pit_own_bias = _fit_pit_platt_calibrator(train_rows, use_own_only=True)
        comp_temp = _fit_compound_temperature_calibrator(train_rows, use_baseline=False)
        comp_base_temp = _fit_compound_temperature_calibrator(train_rows, use_baseline=True)

        pit_cb: Any | None = None
        pit_cb_sc, pit_cb_bs = 1.0, 0.0
        comp_cb: Any | None = None
        comp_cb_t = 1.0
        eff_pit_w = 0.0
        eff_cm_w = 0.0
        if pit_cb_weight > 0.0 or compound_cb_weight > 0.0:
            try:
                cb_mod = __import__("catboost")
                gkf_cb = GroupKFold(
                    n_splits=min(5, max(2, len({r.race_label for r in train_rows})))
                )
                if pit_cb_weight > 0.0:
                    x_tr_f = np.vstack([r.full_x for r in train_rows])
                    y_tr_f = np.array([r.y_pits_next_lap for r in train_rows], dtype=int)
                    g_tr_f = np.array([r.race_label for r in train_rows])
                    oof_cb = np.full(len(train_rows), float(np.mean(y_tr_f)), dtype=float)
                    for tr_i, va_i in gkf_cb.split(x_tr_f, y_tr_f, g_tr_f):
                        m_f = cb_mod.CatBoostClassifier(
                            depth=4,
                            l2_leaf_reg=6.0,
                            learning_rate=0.05,
                            iterations=180,
                            random_seed=42,
                            thread_count=4,
                            verbose=0,
                        )
                        m_f.fit(
                            x_tr_f[tr_i],
                            y_tr_f[tr_i],
                            sample_weight=row_weights[tr_i] if row_weights is not None else None,
                        )
                        oof_cb[va_i] = m_f.predict_proba(x_tr_f[va_i])[:, 1]
                    p_clip = np.clip(oof_cb, 1e-6, 1.0 - 1e-6)
                    lr = LogisticRegression(C=10.0, max_iter=300)
                    lr.fit(np.log(p_clip / (1.0 - p_clip)).reshape(-1, 1), y_tr_f)
                    pit_cb_sc = float(np.clip(lr.coef_[0, 0], 0.3, 3.0))
                    pit_cb_bs = float(np.clip(lr.intercept_[0], -3.0, 3.0))
                    pit_cb = cb_mod.CatBoostClassifier(
                        depth=4,
                        l2_leaf_reg=6.0,
                        learning_rate=0.05,
                        iterations=180,
                        random_seed=42,
                        thread_count=4,
                        verbose=0,
                    )
                    pit_cb.fit(x_tr_f, y_tr_f, sample_weight=row_weights)
                    eff_pit_w = float(np.clip(pit_cb_weight, 0.0, 1.0))

                if compound_cb_weight > 0.0:
                    dry_pits = _filter_dry_pit_rows(train_rows)
                    if len(dry_pits) >= 20:
                        x_cm = np.vstack([r.compound_x for r in dry_pits])
                        y_cm = np.array(
                            [_COMPOUND_TO_IDX[str(r.next_compound)] for r in dry_pits], dtype=int
                        )
                        g_cm = np.array([r.race_label for r in dry_pits])
                        w_cm = (
                            np.array(
                                [label_weights.get(r.race_label, 1.0) for r in dry_pits],
                                dtype=float,
                            )
                            if label_weights is not None
                            else None
                        )
                        oof_cm = np.full((len(dry_pits), 3), 1.0 / 3.0, dtype=float)
                        n_sp_c = min(5, max(2, len({r.race_label for r in dry_pits})))
                        gkf_c = GroupKFold(n_splits=n_sp_c)
                        for tr_i, va_i in gkf_c.split(x_cm, y_cm, g_cm):
                            if np.unique(y_cm[tr_i]).size < 2:
                                continue
                            mc_f = cb_mod.CatBoostClassifier(
                                depth=4,
                                l2_leaf_reg=6.0,
                                learning_rate=0.05,
                                iterations=160,
                                random_seed=42,
                                thread_count=4,
                                verbose=0,
                            )
                            mc_f.fit(
                                x_cm[tr_i],
                                y_cm[tr_i],
                                sample_weight=w_cm[tr_i] if w_cm is not None else None,
                            )
                            raw_va = np.asarray(mc_f.predict_proba(x_cm[va_i]), dtype=float)
                            oof_cm[va_i] = _align_compound_proba(
                                raw_va, np.asarray(mc_f.classes_, dtype=int)
                            )
                        res_t = minimize_scalar(
                            lambda t: float(
                                np.mean(
                                    multiclass_loss_vectors(
                                        y_cm, _apply_temperature_scaling(oof_cm, float(t))
                                    )[0]
                                )
                            ),
                            bounds=(0.3, 3.5),
                            method="bounded",
                        )
                        comp_cb_t = float(res_t.x) if res_t.success else 1.0
                        comp_cb = cb_mod.CatBoostClassifier(
                            depth=4,
                            l2_leaf_reg=6.0,
                            learning_rate=0.05,
                            iterations=160,
                            random_seed=42,
                            thread_count=4,
                            verbose=0,
                        )
                        comp_cb.fit(x_cm, y_cm, sample_weight=w_cm)
                        eff_cm_w = float(np.clip(compound_cb_weight, 0.0, 1.0))
            except ImportError:
                pass

        pit_xgb: Any | None = None
        pit_xgb_sc, pit_xgb_bs = 1.0, 0.0
        comp_xgb: Any | None = None
        comp_xgb_t = 1.0
        eff_pit_xgb_w = 0.0
        eff_cm_xgb_w = 0.0
        if pit_xgb_weight > 0.0 or compound_xgb_weight > 0.0:
            try:
                xgb_sklearn = __import__("xgboost.sklearn", fromlist=["XGBClassifier"])
                xgb_cls = xgb_sklearn.XGBClassifier
                gkf_x = GroupKFold(n_splits=min(5, max(2, len({r.race_label for r in train_rows}))))
                if pit_xgb_weight > 0.0:
                    x_tr_f = np.vstack([r.full_x for r in train_rows])
                    y_tr_f = np.array([r.y_pits_next_lap for r in train_rows], dtype=int)
                    g_tr_f = np.array([r.race_label for r in train_rows])
                    oof_x = np.full(len(train_rows), float(np.mean(y_tr_f)), dtype=float)
                    for tr_i, va_i in gkf_x.split(x_tr_f, y_tr_f, g_tr_f):
                        mx_f = xgb_cls(
                            max_depth=4,
                            min_child_weight=20.0,
                            learning_rate=0.04,
                            n_estimators=140,
                            reg_lambda=4.0,
                            subsample=0.85,
                            colsample_bytree=0.85,
                            eval_metric="logloss",
                            random_state=42,
                            n_jobs=4,
                        )
                        mx_f.fit(
                            x_tr_f[tr_i],
                            y_tr_f[tr_i],
                            sample_weight=row_weights[tr_i] if row_weights is not None else None,
                        )
                        oof_x[va_i] = mx_f.predict_proba(x_tr_f[va_i])[:, 1]
                    p_clip = np.clip(oof_x, 1e-6, 1.0 - 1e-6)
                    lr = LogisticRegression(C=10.0, max_iter=300)
                    lr.fit(np.log(p_clip / (1.0 - p_clip)).reshape(-1, 1), y_tr_f)
                    pit_xgb_sc = float(np.clip(lr.coef_[0, 0], 0.3, 3.0))
                    pit_xgb_bs = float(np.clip(lr.intercept_[0], -3.0, 3.0))
                    pit_xgb = xgb_cls(
                        max_depth=4,
                        min_child_weight=20.0,
                        learning_rate=0.04,
                        n_estimators=140,
                        reg_lambda=4.0,
                        subsample=0.85,
                        colsample_bytree=0.85,
                        eval_metric="logloss",
                        random_state=42,
                        n_jobs=4,
                    )
                    pit_xgb.fit(x_tr_f, y_tr_f, sample_weight=row_weights)
                    eff_pit_xgb_w = float(np.clip(pit_xgb_weight, 0.0, 1.0))

                if compound_xgb_weight > 0.0:
                    dry_pits = _filter_dry_pit_rows(train_rows)
                    if len(dry_pits) >= 20:
                        x_cm = np.vstack([r.compound_x for r in dry_pits])
                        y_cm = np.array(
                            [_COMPOUND_TO_IDX[str(r.next_compound)] for r in dry_pits], dtype=int
                        )
                        g_cm = np.array([r.race_label for r in dry_pits])
                        w_cm = (
                            np.array(
                                [label_weights.get(r.race_label, 1.0) for r in dry_pits],
                                dtype=float,
                            )
                            if label_weights is not None
                            else None
                        )
                        oof_cm = np.full((len(dry_pits), 3), 1.0 / 3.0, dtype=float)
                        n_sp_c = min(5, max(2, len({r.race_label for r in dry_pits})))
                        gkf_c = GroupKFold(n_splits=n_sp_c)
                        for tr_i, va_i in gkf_c.split(x_cm, y_cm, g_cm):
                            if np.unique(y_cm[tr_i]).size < 2:
                                continue
                            mc_x = xgb_cls(
                                max_depth=4,
                                min_child_weight=10.0,
                                learning_rate=0.04,
                                n_estimators=120,
                                reg_lambda=4.0,
                                subsample=0.85,
                                colsample_bytree=0.85,
                                eval_metric="mlogloss",
                                random_state=42,
                                n_jobs=4,
                            )
                            mc_x.fit(
                                x_cm[tr_i],
                                y_cm[tr_i],
                                sample_weight=w_cm[tr_i] if w_cm is not None else None,
                            )
                            raw_va = np.asarray(mc_x.predict_proba(x_cm[va_i]), dtype=float)
                            oof_cm[va_i] = _align_compound_proba(
                                raw_va, np.asarray(mc_x.classes_, dtype=int)
                            )
                        res_t = minimize_scalar(
                            lambda t: float(
                                np.mean(
                                    multiclass_loss_vectors(
                                        y_cm, _apply_temperature_scaling(oof_cm, float(t))
                                    )[0]
                                )
                            ),
                            bounds=(0.3, 3.5),
                            method="bounded",
                        )
                        comp_xgb_t = float(res_t.x) if res_t.success else 1.0
                        comp_xgb = xgb_cls(
                            max_depth=4,
                            min_child_weight=10.0,
                            learning_rate=0.04,
                            n_estimators=120,
                            reg_lambda=4.0,
                            subsample=0.85,
                            colsample_bytree=0.85,
                            eval_metric="mlogloss",
                            random_state=42,
                            n_jobs=4,
                        )
                        comp_xgb.fit(x_cm, y_cm, sample_weight=w_cm)
                        eff_cm_xgb_w = float(np.clip(compound_xgb_weight, 0.0, 1.0))
            except ImportError:
                pass

        return cls(
            pit_baseline=pb0,
            pit_own_model=pm1,
            pit_model=pm2,
            compound_baseline=cb0,
            compound_model=cm1,
            train_pit_rate=pit_rate,
            train_compound_priors=comp_priors,
            pit_logit_scale=pit_scale,
            pit_logit_bias=pit_bias,
            pit_own_logit_scale=pit_own_scale,
            pit_own_logit_bias=pit_own_bias,
            compound_temperature=comp_temp,
            compound_baseline_temperature=comp_base_temp,
            pit_cb_model=pit_cb,
            pit_cb_logit_scale=pit_cb_sc,
            pit_cb_logit_bias=pit_cb_bs,
            pit_cb_weight=eff_pit_w,
            pit_xgb_model=pit_xgb,
            pit_xgb_logit_scale=pit_xgb_sc,
            pit_xgb_logit_bias=pit_xgb_bs,
            pit_xgb_weight=eff_pit_xgb_w,
            compound_cb_model=comp_cb,
            compound_cb_temperature=comp_cb_t,
            compound_cb_weight=eff_cm_w,
            compound_xgb_model=comp_xgb,
            compound_xgb_temperature=comp_xgb_t,
            compound_xgb_weight=eff_cm_xgb_w,
        )

    @classmethod
    def fit_from_races(
        cls,
        train_races: list[RaceData],
        priors: PriorParams,
        race_weights: dict[int, float] | None = None,
        data_dir: Path | None = None,
        pit_cb_weight: float = 0.0,
        compound_cb_weight: float = 0.0,
        pit_xgb_weight: float = 0.0,
        compound_xgb_weight: float = 0.0,
    ) -> PitPolicyBundle:
        """Build causal dataset from train_races and fit all pit-policy models."""
        train_rows = build_pit_hazard_dataset(train_races, priors, data_dir=data_dir)
        label_weights = (
            {
                f"{r.spec.year}_{r.spec.circuit}": race_weights.get(r.spec.session_key, 1.0)
                for r in train_races
            }
            if race_weights is not None
            else None
        )
        return cls.fit(
            train_rows,
            label_weights=label_weights,
            pit_cb_weight=pit_cb_weight,
            compound_cb_weight=compound_cb_weight,
            pit_xgb_weight=pit_xgb_weight,
            compound_xgb_weight=compound_xgb_weight,
        )

    def predict(
        self,
        features: PitPolicyFeatures,
        enforce_two_compound_rule: bool = False,
    ) -> PitPolicyPrediction:
        """Predict next-lap pit probability and conditional next dry compound distribution.

        Defaults to calibrated CM1 probabilities (enforce_two_compound_rule=False) because
        hard-zeroing degrades LogLoss on late 2-stoppers and wet/mixed races; pass
        enforce_two_compound_rule=True only when forcing a legal final dry stop.
        """
        x_full = features.to_full_array().reshape(1, -1)
        x_comp = features.to_compound_array().reshape(1, -1)
        pit_prob = float(self.predict_pit_proba_full(x_full)[0])
        calibrated = self.predict_compound_proba_ml(x_comp)[0]
        probs: dict[str, float] = {
            comp: float(calibrated[idx]) for idx, comp in enumerate(DRY_COMPOUND_CLASSES)
        }
        if enforce_two_compound_rule:
            probs = _apply_two_compound_rule(probs, features)

        recommended: DryCompound = max(DRY_COMPOUND_CLASSES, key=lambda comp: probs[comp])
        return PitPolicyPrediction(
            pit_next_lap_prob=pit_prob,
            next_compound_probs=probs,
            recommended_next_compound=recommended,
        )

    def predict_pit_proba_baseline(self, x_simple: np.ndarray) -> np.ndarray:
        probs = self.pit_baseline.predict_proba(x_simple)[:, 1]
        return np.asarray(np.clip(probs, 0.0, 1.0), dtype=float)

    def predict_pit_proba_own(self, x_own: np.ndarray) -> np.ndarray:
        if len(x_own) <= 2000:
            with threadpool_limits(limits=1, user_api="openmp"):
                raw_probs = np.asarray(self.pit_own_model.predict_proba(x_own)[:, 1], dtype=float)
        else:
            raw_probs = np.asarray(self.pit_own_model.predict_proba(x_own)[:, 1], dtype=float)
        calibrated = _apply_platt_scaling(
            raw_probs, self.pit_own_logit_scale, self.pit_own_logit_bias
        )
        return np.asarray(np.clip(calibrated, 0.0, 1.0), dtype=float)

    def predict_pit_proba_full(self, x_full: np.ndarray) -> np.ndarray:
        if len(x_full) <= 2000:
            with threadpool_limits(limits=1, user_api="openmp"):
                raw_probs = np.asarray(self.pit_model.predict_proba(x_full)[:, 1], dtype=float)
        else:
            raw_probs = np.asarray(self.pit_model.predict_proba(x_full)[:, 1], dtype=float)
        cal_hg = _apply_platt_scaling(raw_probs, self.pit_logit_scale, self.pit_logit_bias)
        w_cb = (
            float(np.clip(self.pit_cb_weight, 0.0, 1.0)) if self.pit_cb_model is not None else 0.0
        )
        w_xgb = (
            float(np.clip(self.pit_xgb_weight, 0.0, 1.0)) if self.pit_xgb_model is not None else 0.0
        )
        w_hg = max(0.0, 1.0 - w_cb - w_xgb)
        w_sum = max(w_cb + w_xgb + w_hg, 1e-9)
        acc = w_hg * cal_hg
        if self.pit_cb_model is not None and w_cb > 0.0:
            raw_cb = np.asarray(self.pit_cb_model.predict_proba(x_full)[:, 1], dtype=float)
            cal_cb = _apply_platt_scaling(raw_cb, self.pit_cb_logit_scale, self.pit_cb_logit_bias)
            acc = acc + w_cb * cal_cb
        if self.pit_xgb_model is not None and w_xgb > 0.0:
            raw_xgb = np.asarray(self.pit_xgb_model.predict_proba(x_full)[:, 1], dtype=float)
            cal_xgb = _apply_platt_scaling(
                raw_xgb, self.pit_xgb_logit_scale, self.pit_xgb_logit_bias
            )
            acc = acc + w_xgb * cal_xgb
        return np.asarray(np.clip(acc / w_sum, 0.0, 1.0), dtype=float)

    def predict_compound_proba_baseline(self, x_comp: np.ndarray) -> np.ndarray:
        raw = np.asarray(
            self.compound_baseline.predict_proba(x_comp[:, _COMPOUND_BASELINE_IDX]),
            dtype=float,
        )
        aligned = _align_compound_proba(raw, np.asarray(self.compound_baseline.classes_, dtype=int))
        return _apply_temperature_scaling(aligned, self.compound_baseline_temperature)

    def predict_compound_proba_ml(self, x_comp: np.ndarray) -> np.ndarray:
        if len(x_comp) <= 2000:
            with threadpool_limits(limits=1, user_api="openmp"):
                raw = np.asarray(self.compound_model.predict_proba(x_comp), dtype=float)
        else:
            raw = np.asarray(self.compound_model.predict_proba(x_comp), dtype=float)
        aligned = _align_compound_proba(raw, np.asarray(self.compound_model.classes_, dtype=int))
        cal_hg = _apply_temperature_scaling(aligned, self.compound_temperature)
        w_cb = (
            float(np.clip(self.compound_cb_weight, 0.0, 1.0))
            if self.compound_cb_model is not None
            else 0.0
        )
        w_xgb = (
            float(np.clip(self.compound_xgb_weight, 0.0, 1.0))
            if self.compound_xgb_model is not None
            else 0.0
        )
        w_hg = max(0.0, 1.0 - w_cb - w_xgb)
        w_sum = max(w_cb + w_xgb + w_hg, 1e-9)
        out = w_hg * cal_hg
        if self.compound_cb_model is not None and w_cb > 0.0:
            raw_cb = np.asarray(self.compound_cb_model.predict_proba(x_comp), dtype=float)
            al_cb = _align_compound_proba(
                raw_cb, np.asarray(self.compound_cb_model.classes_, dtype=int)
            )
            cal_cb = _apply_temperature_scaling(al_cb, self.compound_cb_temperature)
            out = out + w_cb * cal_cb
        if self.compound_xgb_model is not None and w_xgb > 0.0:
            raw_xgb = np.asarray(self.compound_xgb_model.predict_proba(x_comp), dtype=float)
            al_xgb = _align_compound_proba(
                raw_xgb, np.asarray(self.compound_xgb_model.classes_, dtype=int)
            )
            cal_xgb = _apply_temperature_scaling(al_xgb, self.compound_xgb_temperature)
            out = out + w_xgb * cal_xgb
        return out / w_sum


def _score_binary(y: np.ndarray, p: np.ndarray) -> dict[str, float]:
    # Top-5% alert precision & recall (actionable pit-wall alert threshold).
    k = max(1, round(0.05 * len(y)))
    top_idx = np.argsort(p)[-k:]
    top_prec = float(np.mean(y[top_idx]))
    top_rec = float(np.sum(y[top_idx]) / max(np.sum(y), 1.0))
    return {
        "n": float(len(y)),
        "pos_rate": float(np.mean(y)),
        "brier": brier_score(y, p),
        "logloss": log_loss_score(y, p),
        "ece": ece_score(y, p),
        "pr_auc": float(average_precision_score(y, p)),
        "roc_auc": float(roc_auc_score(y, p)),
        "top5pct_precision": top_prec,
        "top5pct_recall": top_rec,
    }


def _score_multiclass(y_true: np.ndarray, probs: np.ndarray) -> dict[str, float]:
    ll_vec, brier_vec = multiclass_loss_vectors(y_true, probs)
    preds = np.argmax(probs, axis=1)
    return {
        "n": float(len(y_true)),
        "logloss": float(np.mean(ll_vec)),
        "brier": float(np.mean(brier_vec)),
        "top1_accuracy": float(np.mean(preds == y_true)),
    }


def _neg_multiclass_log_loss_scorer(
    estimator: HistGradientBoostingClassifier,
    x: np.ndarray,
    y: np.ndarray,
) -> float:
    probs = _align_compound_proba(
        np.asarray(estimator.predict_proba(x), dtype=float),
        np.asarray(estimator.classes_, dtype=int),
    )
    ll_vec, _ = multiclass_loss_vectors(np.asarray(y, dtype=int), probs)
    return -float(np.mean(ll_vec))


def evaluate_pit_trigger_benchmark(
    train_races: list[RaceData],
    eval_splits: dict[str, list[RaceData]],
    priors: PriorParams,
) -> dict[str, object]:
    """Train pit-trigger models strictly on train_2024; evaluate on unseen 2025 & 2026."""
    tr_rows = build_pit_hazard_dataset(train_races, priors)
    pb0, pm1, pm2, train_pit_rate = _fit_pit_hazard_models(tr_rows)
    pit_scale, pit_bias = _fit_pit_platt_calibrator(tr_rows, use_own_only=False)
    pit_own_scale, pit_own_bias = _fit_pit_platt_calibrator(tr_rows, use_own_only=True)

    splits_out: dict[str, dict[str, object]] = {}

    for sp_name, races in eval_splits.items():
        te_rows = build_pit_hazard_dataset(races, priors)
        y_te = np.array([r.y_pits_next_lap for r in te_rows], dtype=float)
        x_te_simple = np.vstack([r.simple_x for r in te_rows])
        x_te_own = np.vstack([r.own_x for r in te_rows])
        x_te_full = np.vstack([r.full_x for r in te_rows])

        p_base = np.full_like(y_te, train_pit_rate)
        p_pb0 = np.asarray(pb0.predict_proba(x_te_simple)[:, 1], dtype=float)
        p_pm1_raw = np.asarray(pm1.predict_proba(x_te_own)[:, 1], dtype=float)
        p_pm1 = _apply_platt_scaling(p_pm1_raw, pit_own_scale, pit_own_bias)
        p_pm2_raw = np.asarray(pm2.predict_proba(x_te_full)[:, 1], dtype=float)
        p_pm2 = _apply_platt_scaling(p_pm2_raw, pit_scale, pit_bias)

        # Permutation importance on unseen split to audit which features genuinely drive PR-AUC.
        perm = permutation_importance(
            pm2,
            x_te_full,
            y_te,
            scoring="average_precision",
            n_repeats=5,
            random_state=42,
        )
        top_feats = sorted(
            zip(ALL_FEATURES, perm.importances_mean.tolist(), strict=True),
            key=lambda x: x[1],
            reverse=True,
        )[:8]

        race_keys = [r.race_label for r in te_rows]
        splits_out[sp_name] = {
            "BaseRate": _score_binary(y_te, p_base),
            "PB0_SimpleLogistic": _score_binary(y_te, p_pb0),
            "PM1_OwnCarGBDT": _score_binary(y_te, p_pm1),
            "PM2_MultiAgentGBDT": _score_binary(y_te, p_pm2),
            "boot_pm2_minus_pb0": cluster_bootstrap_binary_diff(race_keys, y_te, p_pm2, p_pb0),
            "boot_pm2_minus_pm1": cluster_bootstrap_binary_diff(race_keys, y_te, p_pm2, p_pm1),
            "top_features_pr_auc_drop": [
                {"feature": name, "pr_auc_drop": round(val, 4)} for name, val in top_feats
            ],
        }

    return {
        "n_train_car_laps": len(tr_rows),
        "train_pit_rate": train_pit_rate,
        "pit_platt_scale": pit_scale,
        "pit_platt_bias": pit_bias,
        "splits": splits_out,
    }


def evaluate_compound_choice_benchmark(
    train_races: list[RaceData],
    eval_splits: dict[str, list[RaceData]],
    priors: PriorParams,
) -> dict[str, object]:
    """Train conditional dry next-compound models on train_races; evaluate on unseen splits."""
    tr_rows = build_pit_hazard_dataset(train_races, priors)
    tr_dry_pits = _filter_dry_pit_rows(tr_rows)
    bundle = PitPolicyBundle.fit(tr_rows)

    base_prior_vec = np.array(
        [bundle.train_compound_priors[comp] for comp in DRY_COMPOUND_CLASSES],
        dtype=float,
    )
    splits_out: dict[str, dict[str, object]] = {}

    for sp_name, races in eval_splits.items():
        te_rows = build_pit_hazard_dataset(races, priors)
        te_dry_pits = _filter_dry_pit_rows(te_rows)
        if not te_dry_pits:
            splits_out[sp_name] = {"n_dry_pits": 0}
            continue

        y_te = np.array([_COMPOUND_TO_IDX[str(r.next_compound)] for r in te_dry_pits], dtype=int)
        x_te_comp = np.vstack([r.compound_x for r in te_dry_pits])

        p_base = np.tile(base_prior_vec, (len(y_te), 1))
        p_cb0 = bundle.predict_compound_proba_baseline(x_te_comp)
        p_cm1 = bundle.predict_compound_proba_ml(x_te_comp)

        p_cm1_rule = np.empty_like(p_cm1)
        for idx, row in enumerate(te_dry_pits):
            raw_map: dict[str, float] = {
                comp: float(p_cm1[idx, c_i]) for c_i, comp in enumerate(DRY_COMPOUND_CLASSES)
            }
            adj_map = _apply_two_compound_rule(raw_map, row.features)
            for c_i, comp in enumerate(DRY_COMPOUND_CLASSES):
                p_cm1_rule[idx, c_i] = adj_map[comp]

        perm = permutation_importance(
            bundle.compound_model,
            x_te_comp,
            y_te,
            scoring=_neg_multiclass_log_loss_scorer,
            n_repeats=5,
            random_state=42,
        )
        top_feats = sorted(
            zip(COMPOUND_FEATURES, perm.importances_mean.tolist(), strict=True),
            key=lambda x: x[1],
            reverse=True,
        )

        dry_race_keys = [r.race_label for r in te_dry_pits]
        splits_out[sp_name] = {
            "n_dry_pits": len(te_dry_pits),
            "BaseRate": _score_multiclass(y_te, p_base),
            "CB0_CompoundRuleLogistic": _score_multiclass(y_te, p_cb0),
            "CM1_CompoundGBDT": _score_multiclass(y_te, p_cm1),
            "CM1_CompoundGBDT_RuleEnforced": _score_multiclass(y_te, p_cm1_rule),
            "boot_cm1_minus_cb0": cluster_bootstrap_multiclass_diff(
                dry_race_keys, y_te, p_cm1, p_cb0
            ),
            "boot_cm1_rule_minus_cb0": cluster_bootstrap_multiclass_diff(
                dry_race_keys, y_te, p_cm1_rule, p_cb0
            ),
            "permutation_importance_logloss_increase": [
                {"feature": name, "logloss_increase": round(val, 5)} for name, val in top_feats
            ],
        }

    return {
        "n_train_dry_pits": len(tr_dry_pits),
        "train_compound_priors": bundle.train_compound_priors,
        "compound_temperature": bundle.compound_temperature,
        "splits": splits_out,
    }
