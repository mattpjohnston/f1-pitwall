"""Strictly causal stint-pace forecasters and offline prior fitting."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Literal, Protocol

import numpy as np

from f1_core.core.types import DRY_COMPOUNDS, WET_COMPOUNDS, LapRecord, RaceData

PoolingMode = Literal["none", "flat", "team_adaptive"]

STANDARD_FUEL_BURN_S_PER_LAP = 0.060


@dataclass(frozen=True)
class Forecast:
    mean: float
    std: float


@dataclass(frozen=True)
class PriorParams:
    """Parameters estimated strictly on training races (zero holdout leakage)."""

    fuel_burn_s_per_lap: float
    dirty_air_amp_s: float
    dirty_air_tau_s: float
    dirty_air_decay_rho: float
    track_temp_coef: float
    obs_var: float
    traffic_obs_var_extra: float
    drift_var_per_lap: float
    between_car_slope_var: float
    forgetting_lambda: float
    global_compound_slope_mean: dict[str, float]
    global_compound_slope_var: dict[str, float]
    circuit_compound_slope_mean: dict[tuple[str, str], float]
    circuit_compound_slope_var: dict[tuple[str, str], float]
    compound_pace_offset_vs_medium: dict[str, float]
    b0_horizon_std: dict[int, float]
    b1_horizon_std: dict[int, float]
    pit_lane_median_by_circuit: dict[str, float]
    pit_lane_global_median: float
    pit_stop_std: float
    out_lap_penalty_s: float
    out_lap_penalty_std: float
    sc_hazard_per_lap: float
    vsc_hazard_per_lap: float
    wet_to_dry_pace_gain_s: float = -4.0

    def slope_prior(self, circuit: str, compound: str) -> tuple[float, float]:
        key = (circuit, compound)
        if key in self.circuit_compound_slope_mean:
            return (
                self.circuit_compound_slope_mean[key],
                self.circuit_compound_slope_var[key],
            )
        mean = self.global_compound_slope_mean.get(compound, 0.06)
        var = self.global_compound_slope_var.get(compound, 0.0025)
        return (mean, var)


def fit_priors(train_races: list[RaceData]) -> PriorParams:
    """Fit all population/circuit/compound priors strictly on training races."""
    # 1. Jointly estimate fuel burn (vs lap_number), tyre deg (vs tyre_age per compound),
    # dirty-air proximity penalty, and track temp slope using within-stint differences
    # and multi-stint within-driver-race fixed effects.
    tau_air = 1.6  # seconds of gap e-folding scale (physically ~1.5-2.0s dirty-air wake)
    compounds_order = ["SOFT", "MEDIUM", "HARD", "INTERMEDIATE", "WET"]
    comp_idx = {c: i for i, c in enumerate(compounds_order)}

    # Demean within (session_key, driver_number, stint_number) -> identifies within-stint
    # (beta_comp - fuel_burn), dirty_air, track_temp; and within (session_key, driver_number)
    # on same compound across stints -> separates fuel_burn from tyre_age!
    stint_groups: dict[tuple[int, int, int], list[LapRecord]] = {}
    driver_race_groups: dict[tuple[int, int], list[LapRecord]] = {}

    for race in train_races:
        for lap in race.laps:
            if not lap.is_clean or lap.compound not in comp_idx:
                continue
            stint_groups.setdefault(
                (lap.session_key, lap.driver_number, lap.stint_number), []
            ).append(lap)
            driver_race_groups.setdefault((lap.session_key, lap.driver_number), []).append(lap)

    # First pass: estimate fuel burn vs tyre age within (race, driver) across dry stints.
    # Features: [lap_number, age*I(S), age*I(M), age*I(H), I(S), I(H), exp(-gap/tau), track_temp]
    dr_x: list[list[float]] = []
    dr_y: list[float] = []
    for laps in driver_race_groups.values():
        dry = [lp for lp in laps if lp.compound in DRY_COMPOUNDS]
        if len(dry) < 12:
            continue
        feats = np.array(
            [
                [
                    float(lp.lap_number),
                    float(lp.tyre_age) if lp.compound == "SOFT" else 0.0,
                    float(lp.tyre_age) if lp.compound == "MEDIUM" else 0.0,
                    float(lp.tyre_age) if lp.compound == "HARD" else 0.0,
                    1.0 if lp.compound == "SOFT" else 0.0,
                    1.0 if lp.compound == "HARD" else 0.0,
                    float(np.exp(-lp.gap_ahead_start / tau_air)),
                    float(lp.track_temp),
                ]
                for lp in dry
            ],
            dtype=float,
        )
        y = np.array([lp.lap_duration for lp in dry], dtype=float)
        # Demean within driver-race (eliminates car/driver/circuit fixed effect)
        feats -= feats.mean(axis=0, keepdims=True)
        y -= y.mean()
        dr_x.append(feats.tolist())
        dr_y.extend(y.tolist())

    if dr_x:
        X_dr = np.vstack([np.asarray(m, dtype=float) for m in dr_x])
        y_dr = np.asarray(dr_y, dtype=float)
        ridge = np.diag([1e-3] * X_dr.shape[1])
        coef_dr = np.linalg.solve(X_dr.T @ X_dr + ridge, X_dr.T @ y_dr)
        # Clamp fuel burn to physically plausible F1 range [0.04, 0.09] s/lap
        # (protects against track-evolution collinearity).
        fuel_burn = float(np.clip(-coef_dr[0], 0.045, 0.085))
        dirty_air_amp = float(np.clip(coef_dr[6], 0.10, 1.20))
        track_temp_coef = float(np.clip(coef_dr[7], -0.05, 0.05))
        comp_offset_vs_med = {
            "SOFT": float(np.clip(coef_dr[4], -1.0, 0.2)),
            "MEDIUM": 0.0,
            "HARD": float(np.clip(coef_dr[5], -0.1, 1.2)),
            "INTERMEDIATE": 0.0,
            "WET": 0.0,
        }
    else:
        fuel_burn = STANDARD_FUEL_BURN_S_PER_LAP
        dirty_air_amp = 0.45
        track_temp_coef = 0.0
        comp_offset_vs_med = {"SOFT": -0.35, "MEDIUM": 0.0, "HARD": 0.35}

    # Estimate lag-1 traffic persistence rho from gap_ahead_start[i] -> gap_ahead_start[i+1].
    air_prev: list[float] = []
    air_next: list[float] = []
    for laps in stint_groups.values():
        laps_sorted = sorted(laps, key=lambda x: x.lap_number)
        for i in range(len(laps_sorted) - 1):
            if laps_sorted[i + 1].lap_number == laps_sorted[i].lap_number + 1:
                air_prev.append(float(np.exp(-laps_sorted[i].gap_ahead_start / tau_air)))
                air_next.append(float(np.exp(-laps_sorted[i + 1].gap_ahead_start / tau_air)))
    if len(air_prev) > 20:
        ap = np.asarray(air_prev)
        an = np.asarray(air_next)
        ap_c = ap - ap.mean()
        an_c = an - an.mean()
        denom_rho = float(np.sqrt(max(np.dot(ap_c, ap_c) * np.dot(an_c, an_c), 1e-9)))
        rho = float(np.clip(np.dot(ap_c, an_c) / denom_rho, 0.45, 0.90))
    else:
        rho = 0.78

    # 2. Per-stint degradation slopes & residual variances (fuel + traffic + temp adjusted).
    slopes_by_comp: dict[str, list[float]] = {}
    denoms_by_comp: dict[str, list[float]] = {}
    slopes_by_circ_comp: dict[tuple[str, str], list[float]] = {}
    denoms_by_circ_comp: dict[tuple[str, str], list[float]] = {}
    clean_resids: list[float] = []
    traffic_resids: list[float] = []
    drift_sq_diffs: list[float] = []

    for laps in stint_groups.values():
        laps_sorted = sorted(laps, key=lambda x: x.lap_number)
        if len(laps_sorted) < 5:
            continue
        t0_temp = laps_sorted[0].track_temp
        ages = np.array([float(lp.tyre_age) for lp in laps_sorted], dtype=float)
        z = np.array(
            [
                lp.lap_duration
                + fuel_burn * lp.lap_number
                - dirty_air_amp * np.exp(-lp.gap_ahead_start / tau_air)
                - track_temp_coef * (lp.track_temp - t0_temp)
                for lp in laps_sorted
            ],
            dtype=float,
        )
        # Fit simple within-stint linear slope
        a_centered = ages - ages.mean()
        denom = float(np.dot(a_centered, a_centered))
        if denom < 8.0:
            continue
        slope = float(np.dot(a_centered, z - z.mean()) / denom)
        if -0.15 <= slope <= 0.45:
            comp = laps_sorted[0].compound
            circ = laps_sorted[0].circuit
            slopes_by_comp.setdefault(comp, []).append(slope)
            denoms_by_comp.setdefault(comp, []).append(denom)
            slopes_by_circ_comp.setdefault((circ, comp), []).append(slope)
            denoms_by_circ_comp.setdefault((circ, comp), []).append(denom)

        intercept = float(z.mean() - slope * ages.mean())
        preds = intercept + slope * ages
        resids = z - preds
        for lp, r in zip(laps_sorted, resids, strict=True):
            if abs(r) > 2.5:
                continue
            if lp.gap_ahead_start < 1.5:
                traffic_resids.append(float(r))
            else:
                clean_resids.append(float(r))

        # Estimate lap-to-lap innovation/drift on consecutive residuals
        for i in range(len(resids) - 1):
            if (
                laps_sorted[i + 1].lap_number == laps_sorted[i].lap_number + 1
                and abs(resids[i]) < 2.0
                and abs(resids[i + 1]) < 2.0
            ):
                drift_sq_diffs.append(float((resids[i + 1] - resids[i]) ** 2))

    obs_var = float(np.clip(np.var(clean_resids), 0.04, 0.35)) if clean_resids else 0.12
    traffic_var_tot = float(np.var(traffic_resids)) if traffic_resids else obs_var + 0.12
    traffic_obs_var_extra = float(np.clip(traffic_var_tot - obs_var, 0.04, 0.40))
    # Subtract 2*obs_var (first-difference white-noise inflation) to isolate random-walk drift.
    if drift_sq_diffs:
        diff_var = float(np.mean(drift_sq_diffs))
        drift_var_per_lap = float(np.clip(0.5 * (diff_var - 2.0 * obs_var), 0.002, 0.03))
    else:
        drift_var_per_lap = 0.015

    # DerSimonian-Laird excess slope variance: subtract OLS sampling variance (obs_var / S_xx).
    global_mean: dict[str, float] = {}
    global_var: dict[str, float] = {}
    for c in compounds_order:
        vals = slopes_by_comp.get(c, [])
        dems = denoms_by_comp.get(c, [])
        if len(vals) >= 3:
            raw_v = float(np.var(vals))
            samp_v = float(np.mean([obs_var / max(d, 1.0) for d in dems]))
            excess_v = max(raw_v - samp_v, 0.0002)
            global_mean[c] = float(np.median(vals))
            global_var[c] = float(np.clip(excess_v, 0.0002, 0.0015))
        else:
            global_mean[c] = {"SOFT": 0.09, "MEDIUM": 0.065, "HARD": 0.045}.get(c, 0.06)
            global_var[c] = 0.0012

    # Empirical-Bayes shrinkage for circuit-compound priors toward compound global prior
    circ_mean: dict[tuple[str, str], float] = {}
    circ_var: dict[tuple[str, str], float] = {}
    within_race_vars: list[float] = []
    for (circ, comp), vals in slopes_by_circ_comp.items():
        dems = denoms_by_circ_comp[(circ, comp)]
        samp_v = float(np.mean([obs_var / max(d, 1.0) for d in dems]))
        if len(vals) >= 4:
            within_race_vars.append(max(float(np.var(vals)) - samp_v, 0.0002))
        g_m = global_mean.get(comp, 0.06)
        g_v = global_var.get(comp, 0.0012)
        n = len(vals)
        emp_m = float(np.mean(vals))
        shrink_m = (n * emp_m + 4.0 * g_m) / (n + 4.0)
        emp_v = max(float(np.var(vals)) - samp_v, 0.0002) if n >= 3 else g_v
        shrink_v = float(np.clip((n * emp_v + 4.0 * g_v) / (n + 4.0), 0.0002, 0.0015))
        circ_mean[(circ, comp)] = shrink_m
        circ_var[(circ, comp)] = shrink_v

    between_car_var = (
        float(np.clip(np.median(within_race_vars), 0.0002, 0.0012)) if within_race_vars else 0.0006
    )

    # 3. Net pit loss by circuit, stationary stop std, and positive out-lap warm-up penalty
    lane_by_circ: dict[str, list[float]] = {}
    net_loss_by_circ: dict[str, list[float]] = {}
    all_lanes: list[float] = []
    all_net_losses: list[float] = []
    stop_resids: list[float] = []
    out_lap_excess: list[float] = []
    total_race_laps = 0
    sc_events = 0
    vsc_events = 0

    for race in train_races:
        total_race_laps += race.total_laps
        for iv in race.neutralized:
            if iv.kind == "SC":
                sc_events += 1
            elif iv.kind == "VSC":
                vsc_events += 1
        lap_map = {(lp.driver_number, lp.lap_number): lp for lp in race.laps}
        for p in race.pits:
            if not p.is_neutralized and 12.0 <= p.lane_duration <= 35.0:
                lane_by_circ.setdefault(race.circuit, []).append(p.lane_duration)
                all_lanes.append(p.lane_duration)
                if p.stop_duration is not None and 1.8 <= p.stop_duration <= 8.0:
                    stop_resids.append(p.stop_duration)
            in_lap = lap_map.get((p.driver_number, p.lap_number))
            out_lap = lap_map.get((p.driver_number, p.lap_number + 1))
            ref_before = lap_map.get((p.driver_number, p.lap_number - 1))
            ref_after = lap_map.get((p.driver_number, p.lap_number + 2))
            if (
                not p.is_neutralized
                and in_lap is not None
                and out_lap is not None
                and ref_before is not None
                and ref_after is not None
                and ref_before.is_clean
                and ref_after.is_clean
                and not out_lap.is_neutralized
            ):
                normal_2 = ref_before.lap_duration + ref_after.lap_duration
                total_net = (in_lap.lap_duration + out_lap.lap_duration) - normal_2
                if 10.0 <= total_net <= 42.0:
                    net_loss_by_circ.setdefault(race.circuit, []).append(float(total_net))
                    all_net_losses.append(float(total_net))
                    # Subtract pit-lane time net of skipped main-straight (~2.0s) to isolate warm-up
                    warm_delta = total_net - (p.lane_duration - 2.0)
                    if -2.0 <= warm_delta <= 8.0:
                        out_lap_excess.append(float(warm_delta))

    raw_lane_global = float(np.median(all_lanes)) if all_lanes else 22.0
    pit_stop_std = float(np.clip(np.std(stop_resids), 0.4, 2.0)) if stop_resids else 0.85
    out_pen = float(np.clip(np.median(out_lap_excess), 0.5, 5.0)) if out_lap_excess else 1.5
    out_pen_std = float(np.clip(np.std(out_lap_excess), 0.5, 2.5)) if out_lap_excess else 1.2
    pit_lane_by_circ: dict[str, float] = {}
    for c, lanes in lane_by_circ.items():
        nets = net_loss_by_circ.get(c, [])
        if len(nets) >= 3:
            pit_lane_by_circ[c] = max(float(np.median(nets)) - out_pen, 10.0)
        else:
            pit_lane_by_circ[c] = max(float(np.median(lanes)) - 0.3 - out_pen, 10.0)
    pit_lane_global = (
        max(float(np.median(all_net_losses)) - out_pen, 10.0)
        if all_net_losses
        else max(raw_lane_global - 0.3 - out_pen, 10.0)
    )
    sc_hazard = float(sc_events / max(total_race_laps, 1))
    vsc_hazard = float(vsc_events / max(total_race_laps, 1))

    wet_dry_deltas: list[float] = []
    for race in train_races:
        if not race.has_rain:
            continue
        rmap = {(lp.driver_number, lp.lap_number): lp for lp in race.laps}
        for p in race.pits:
            if p.compound_before in ("INTERMEDIATE", "WET") and p.compound_after in DRY_COMPOUNDS:
                pre = rmap.get((p.driver_number, p.lap_number - 1))
                post = rmap.get((p.driver_number, p.lap_number + 2))
                if (
                    pre is not None
                    and post is not None
                    and pre.is_clean
                    and post.is_clean
                    and pre.compound == p.compound_before
                    and post.compound == p.compound_after
                ):
                    wet_dry_deltas.append(float(post.lap_duration - pre.lap_duration))
    wet_to_dry_gain = (
        float(np.clip(np.median(wet_dry_deltas), -6.5, -1.5)) if wet_dry_deltas else -4.0
    )

    # 4. Calibrate empirical horizon residual std for B0 and B1 strictly on training races.
    base_priors = PriorParams(
        fuel_burn_s_per_lap=fuel_burn,
        dirty_air_amp_s=dirty_air_amp,
        dirty_air_tau_s=tau_air,
        dirty_air_decay_rho=rho,
        track_temp_coef=track_temp_coef,
        obs_var=obs_var,
        traffic_obs_var_extra=traffic_obs_var_extra,
        drift_var_per_lap=drift_var_per_lap,
        between_car_slope_var=between_car_var,
        forgetting_lambda=0.95,
        global_compound_slope_mean=global_mean,
        global_compound_slope_var=global_var,
        circuit_compound_slope_mean=circ_mean,
        circuit_compound_slope_var=circ_var,
        compound_pace_offset_vs_medium=comp_offset_vs_med,
        b0_horizon_std={1: 0.6, 3: 0.8, 5: 1.0, 10: 1.4},
        b1_horizon_std={1: 0.55, 3: 0.75, 5: 0.95, 10: 1.3},
        pit_lane_median_by_circuit=pit_lane_by_circ,
        pit_lane_global_median=pit_lane_global,
        pit_stop_std=pit_stop_std,
        out_lap_penalty_s=out_pen,
        out_lap_penalty_std=out_pen_std,
        sc_hazard_per_lap=sc_hazard,
        vsc_hazard_per_lap=vsc_hazard,
        wet_to_dry_pace_gain_s=wet_to_dry_gain,
    )

    b0_stds = _calibrate_baseline_horizon_stds(train_races, base_priors, "b0")
    b1_stds = _calibrate_baseline_horizon_stds(train_races, base_priors, "b1")

    return PriorParams(
        fuel_burn_s_per_lap=fuel_burn,
        dirty_air_amp_s=dirty_air_amp,
        dirty_air_tau_s=tau_air,
        dirty_air_decay_rho=rho,
        track_temp_coef=track_temp_coef,
        obs_var=obs_var,
        traffic_obs_var_extra=traffic_obs_var_extra,
        drift_var_per_lap=drift_var_per_lap,
        between_car_slope_var=between_car_var,
        forgetting_lambda=0.95,
        global_compound_slope_mean=global_mean,
        global_compound_slope_var=global_var,
        circuit_compound_slope_mean=circ_mean,
        circuit_compound_slope_var=circ_var,
        compound_pace_offset_vs_medium=comp_offset_vs_med,
        b0_horizon_std=b0_stds,
        b1_horizon_std=b1_stds,
        pit_lane_median_by_circuit=pit_lane_by_circ,
        pit_lane_global_median=pit_lane_global,
        pit_stop_std=pit_stop_std,
        out_lap_penalty_s=out_pen,
        out_lap_penalty_std=out_pen_std,
        sc_hazard_per_lap=sc_hazard,
        vsc_hazard_per_lap=vsc_hazard,
        wet_to_dry_pace_gain_s=wet_to_dry_gain,
    )


class CausalForecaster(Protocol):
    name: str

    def reset(self, circuit: str) -> None: ...
    def observe(self, lap: LapRecord) -> None: ...
    def predict(self, driver_number: int, horizon: int) -> Forecast | None: ...
    def predict_cumulative(self, driver_number: int, horizon: int) -> Forecast | None: ...


@dataclass
class _CausalStintState:
    stint_number: int
    compound: str
    last_lap: LapRecord
    clean_laps: list[LapRecord] = field(default_factory=list)


@dataclass
class _RegimeWindowState:
    wet_regime: bool = False
    streak: int = 0


def _is_causal_clean(
    lap: LapRecord,
    race_clean_durs: list[float],
    stint_clean_durs: list[float],
    regime_state: _RegimeWindowState | None = None,
) -> bool:
    is_wet = lap.rainfall > 0 or lap.compound in WET_COMPOUNDS
    if (
        lap.lap_number <= 1
        or lap.is_pit_in
        or lap.is_pit_out
        or lap.is_neutralized
        or lap.lap_duration < 45.0
        or lap.lap_duration > 165.0
    ):
        return False
    if regime_state is not None:
        if is_wet != regime_state.wet_regime:
            regime_state.streak += 1
            if regime_state.streak >= 3:
                regime_state.wet_regime = is_wet
                regime_state.streak = 0
                race_clean_durs.clear()
        else:
            regime_state.streak = 0
    if len(race_clean_durs) >= 10:
        recent = race_clean_durs[-40:]
        race_ref = float(np.percentile(recent, 35))
        mult = 1.22 if is_wet else 1.15
        if lap.lap_duration > race_ref * mult:
            return False
    if len(stint_clean_durs) >= 2:
        stint_ref = float(np.median(stint_clean_durs[-5:]))
        if lap.lap_duration - stint_ref > 4.0:
            return False
    return True


class FuelPersistenceForecaster:
    """B0: Last clean lap adjusted only by standard 0.060 s/lap fuel burn."""

    name = "B0_FuelPersistence"

    def __init__(self, priors: PriorParams) -> None:
        self.priors = priors
        self._race_clean: list[float] = []
        self._regime_state = _RegimeWindowState()
        self._states: dict[int, _CausalStintState] = {}

    def reset(self, circuit: str) -> None:
        self._race_clean = []
        self._regime_state = _RegimeWindowState()
        self._states = {}

    def observe(self, lap: LapRecord) -> None:
        st = self._states.get(lap.driver_number)
        if st is None or st.stint_number != lap.stint_number:
            st = _CausalStintState(lap.stint_number, lap.compound, lap)
            self._states[lap.driver_number] = st
        else:
            st.last_lap = lap

        stint_durs = [x.lap_duration for x in st.clean_laps]
        if _is_causal_clean(lap, self._race_clean, stint_durs, self._regime_state):
            st.clean_laps.append(lap)
            self._race_clean.append(lap.lap_duration)

    def predict(self, driver_number: int, horizon: int) -> Forecast | None:
        st = self._states.get(driver_number)
        if st is None or not st.clean_laps:
            return None
        last = st.clean_laps[-1]
        # Fuel-adjusted persistence from last clean lap
        dt_laps = (st.last_lap.lap_number + horizon) - last.lap_number
        mean = last.lap_duration - STANDARD_FUEL_BURN_S_PER_LAP * dt_laps
        std = self.priors.b0_horizon_std.get(horizon, 0.55 + 0.08 * horizon)
        return Forecast(mean=mean, std=std)

    def predict_cumulative(self, driver_number: int, horizon: int) -> Forecast | None:
        preds = [self.predict(driver_number, h) for h in range(1, horizon + 1)]
        if any(p is None for p in preds):
            return None
        mean = sum(p.mean for p in preds if p is not None)
        # Approximate positively correlated error across horizon
        single_std = self.priors.b0_horizon_std.get(horizon, 0.55 + 0.08 * horizon)
        return Forecast(mean=mean, std=float(single_std * np.sqrt(horizon) * 1.4))


class OnlineLocalLinearForecaster:
    """B1: Strong simple causal baseline — per-stint ridge linear trend + traffic dummy."""

    name = "B1_LocalLinearTrend"

    def __init__(self, priors: PriorParams) -> None:
        self.priors = priors
        self._race_clean: list[float] = []
        self._regime_state = _RegimeWindowState()
        self._states: dict[int, _CausalStintState] = {}

    def reset(self, circuit: str) -> None:
        self._race_clean = []
        self._regime_state = _RegimeWindowState()
        self._states = {}

    def observe(self, lap: LapRecord) -> None:
        st = self._states.get(lap.driver_number)
        if st is None or st.stint_number != lap.stint_number:
            st = _CausalStintState(lap.stint_number, lap.compound, lap)
            self._states[lap.driver_number] = st
        else:
            st.last_lap = lap

        stint_durs = [x.lap_duration for x in st.clean_laps]
        if _is_causal_clean(lap, self._race_clean, stint_durs, self._regime_state):
            st.clean_laps.append(lap)
            self._race_clean.append(lap.lap_duration)

    def _fit_car_stint(self, st: _CausalStintState) -> tuple[float, float]:
        comp_slope = self.priors.global_compound_slope_mean.get(st.compound, 0.06)
        fuel = self.priors.fuel_burn_s_per_lap
        # Fuel + simple binary dirty-air adjustment (<1.5s)
        ages = np.array([float(lp.tyre_age) for lp in st.clean_laps], dtype=float)
        adj_y = np.array(
            [
                lp.lap_duration + fuel * lp.lap_number - (0.35 if lp.gap_ahead_start < 1.5 else 0.0)
                for lp in st.clean_laps
            ],
            dtype=float,
        )
        if len(ages) < 3:
            slope = comp_slope
            intercept = float(np.mean(adj_y - slope * ages))
            return intercept, slope

        # Ridge regression shrinking slope toward global compound prior (lambda=25)
        a_mean = float(ages.mean())
        y_mean = float(adj_y.mean())
        da = ages - a_mean
        dy = adj_y - y_mean
        ridge_lam = 25.0
        slope = float((np.dot(da, dy) + ridge_lam * comp_slope) / (np.dot(da, da) + ridge_lam))
        slope = float(np.clip(slope, -0.10, 0.35))
        intercept = y_mean - slope * a_mean
        return intercept, slope

    def predict(self, driver_number: int, horizon: int) -> Forecast | None:
        st = self._states.get(driver_number)
        if st is None or not st.clean_laps:
            return None
        intercept, slope = self._fit_car_stint(st)
        fut_lap = st.last_lap.lap_number + horizon
        fut_age = st.last_lap.tyre_age + horizon
        in_traffic = 1.0 if st.last_lap.gap_ahead_finish < 1.5 else 0.0
        mean = (
            intercept
            + slope * fut_age
            - self.priors.fuel_burn_s_per_lap * fut_lap
            + 0.35 * in_traffic * (0.8**horizon)
        )
        std = self.priors.b1_horizon_std.get(horizon, 0.50 + 0.075 * horizon)
        return Forecast(mean=mean, std=std)

    def predict_cumulative(self, driver_number: int, horizon: int) -> Forecast | None:
        preds = [self.predict(driver_number, h) for h in range(1, horizon + 1)]
        if any(p is None for p in preds):
            return None
        mean = sum(p.mean for p in preds if p is not None)
        single_std = self.priors.b1_horizon_std.get(horizon, 0.50 + 0.075 * horizon)
        return Forecast(mean=mean, std=float(single_std * np.sqrt(horizon) * 1.4))


@dataclass
class _PoolStintSummary:
    compound: str
    team_name: str
    ages: list[float] = field(default_factory=list)
    lap_numbers: list[int] = field(default_factory=list)
    z_vals: list[float] = field(default_factory=list)
    weights: list[float] = field(default_factory=list)


class HierarchicalOnlineForecaster:
    """M1: Causal Bayesian linear + local-level state-space stint filter."""

    def __init__(
        self,
        priors: PriorParams,
        use_cross_car_pooling: bool = True,
        pooling_mode: PoolingMode | None = None,
    ) -> None:
        self.priors = priors
        if pooling_mode is not None:
            self.pooling_mode: PoolingMode = pooling_mode
        else:
            self.pooling_mode = "flat" if use_cross_car_pooling else "none"
        self.use_cross_car_pooling = self.pooling_mode != "none"
        name_map: dict[PoolingMode, str] = {
            "none": "M1_NoPool_Ablation",
            "flat": "M1_HierarchicalPool",
            "team_adaptive": "M1_v2_TeamClustered",
        }
        self.name = name_map[self.pooling_mode]
        self._circuit = ""
        self._race_start_temp: float | None = None
        self._race_clean: list[float] = []
        self._regime_state = _RegimeWindowState()
        self._states: dict[int, _CausalStintState] = {}
        # Stores ALL observed stints (completed and ongoing) up to current timestamp for pooling
        self._all_stints: dict[tuple[int, int], _PoolStintSummary] = {}
        # Compound-neutral persistent driver+car latent pace posterior (mean, var) in seconds
        self._car_latent_pace: dict[int, tuple[float, float]] = {}
        self._recent_dry_z: list[float] = []
        self._prerace_pace_priors: dict[int, tuple[float, float]] = {}
        self._comp_offsets: dict[str, float] = dict(priors.compound_pace_offset_vs_medium)

    def reset(self, circuit: str) -> None:
        self._circuit = circuit
        self._race_start_temp = None
        self._race_clean = []
        self._regime_state = _RegimeWindowState()
        self._states = {}
        self._all_stints = {}
        self._car_latent_pace = {}
        self._recent_dry_z = []
        self._prerace_pace_priors = {}
        self._comp_offsets = dict(self.priors.compound_pace_offset_vs_medium)

    def set_prerace_priors(
        self,
        pace_priors_by_driver: dict[int, tuple[float, float]] | None = None,
        comp_offsets: dict[str, float] | None = None,
    ) -> None:
        """Seed causal pre-race compound-neutral pace priors and weekend compound offsets."""
        if comp_offsets is not None:
            self._comp_offsets.update({k: float(v) for k, v in comp_offsets.items()})
        if pace_priors_by_driver is not None:
            self._prerace_pace_priors = {
                dn: (float(m), float(max(v, 0.04))) for dn, (m, v) in pace_priors_by_driver.items()
            }

    def persistent_pace(self, driver_number: int) -> tuple[float, float] | None:
        """Return causal compound-neutral persistent (mean_s, var) for driver_number."""
        delta_pair = self._car_latent_pace.get(driver_number)
        if delta_pair is not None and self._recent_dry_z:
            field_ref = float(np.median(self._recent_dry_z[-20:]))
            return (field_ref + delta_pair[0], delta_pair[1])
        return self._prerace_pace_priors.get(driver_number)

    def stint_clean_count(self, driver_number: int) -> int:
        """Return count of clean laps observed in the driver's current active stint."""
        st = self._states.get(driver_number)
        return len(st.clean_laps) if st is not None else 0

    def _adjust_lap(self, lap: LapRecord) -> float:
        p = self.priors
        t0 = self._race_start_temp if self._race_start_temp is not None else lap.track_temp
        air_pen = p.dirty_air_amp_s * float(np.exp(-lap.gap_ahead_start / p.dirty_air_tau_s))
        temp_adj = p.track_temp_coef * (lap.track_temp - t0)
        return lap.lap_duration + p.fuel_burn_s_per_lap * lap.lap_number - air_pen - temp_adj

    def observe(self, lap: LapRecord) -> None:
        if self._race_start_temp is None:
            self._race_start_temp = lap.track_temp

        st = self._states.get(lap.driver_number)
        if st is None or st.stint_number != lap.stint_number:
            st = _CausalStintState(lap.stint_number, lap.compound, lap)
            self._states[lap.driver_number] = st
        else:
            st.last_lap = lap

        stint_durs = [x.lap_duration for x in st.clean_laps]
        if _is_causal_clean(lap, self._race_clean, stint_durs, self._regime_state):
            z = self._adjust_lap(lap)
            st.clean_laps.append(lap)
            self._race_clean.append(lap.lap_duration)
            obs_r = self.priors.obs_var + (
                self.priors.traffic_obs_var_extra if lap.gap_ahead_start < 1.5 else 0.0
            )
            key = (lap.driver_number, lap.stint_number)
            ps = self._all_stints.get(key)
            if ps is None:
                ps = _PoolStintSummary(compound=lap.compound, team_name=lap.team_name)
                self._all_stints[key] = ps
            ps.ages.append(float(lap.tyre_age))
            ps.lap_numbers.append(lap.lap_number)
            ps.z_vals.append(z)
            ps.weights.append(1.0 / obs_r)

            if lap.compound in DRY_COMPOUNDS and lap.rainfall == 0:
                p = self.priors
                t0 = self._race_start_temp
                air_pen = p.dirty_air_amp_s * float(
                    np.exp(-lap.gap_ahead_start / p.dirty_air_tau_s)
                )
                shrunk_air = min(0.45 * air_pen, 0.35)
                temp_adj = p.track_temp_coef * (lap.track_temp - t0)
                comp_off = self._comp_offsets.get(lap.compound, 0.0)
                slope_prior, _ = p.slope_prior(self._circuit, lap.compound)
                z_neutral = (
                    lap.lap_duration
                    + p.fuel_burn_s_per_lap * lap.lap_number
                    - shrunk_air
                    - temp_adj
                    - comp_off
                    - max(slope_prior, 0.0) * float(lap.tyre_age)
                )
                obs_var_k = obs_r + 0.015 * float(lap.tyre_age)
                self._recent_dry_z.append(float(z_neutral))
                if len(self._recent_dry_z) > 60:
                    del self._recent_dry_z[:-40]
                field_ref = float(np.median(self._recent_dry_z[-20:]))
                if abs(z_neutral - field_ref) <= 4.5:
                    delta_obs = float(np.clip(z_neutral - field_ref, -3.5, 3.5))
                    prev = self._car_latent_pace.get(lap.driver_number)
                    if prev is None:
                        self._car_latent_pace[lap.driver_number] = (
                            delta_obs,
                            max(obs_var_k, 0.25),
                        )
                    else:
                        m_prev, v_prev = prev
                        v_pred = min(v_prev + 0.008, 0.6)
                        k_gain = v_pred / (v_pred + obs_var_k)
                        innov = float(np.clip(delta_obs - m_prev, -1.2, 1.2))
                        m_new = float(np.clip(m_prev + k_gain * innov, -3.5, 3.5))
                        v_new = max((1.0 - k_gain) * v_pred, 0.02)
                        self._car_latent_pace[lap.driver_number] = (m_new, float(v_new))

    def _pooled_compound_prior(
        self,
        compound: str,
        exclude_key: tuple[int, int],
        team_name: str | None = None,
    ) -> tuple[float, float]:
        if compound in WET_COMPOUNDS:
            return 0.0, 0.0001
        prior_m, prior_v = self.priors.slope_prior(self._circuit, compound)
        if self.pooling_mode == "none":
            return max(prior_m, 0.0), prior_v

        tau2_within = min(self.priors.between_car_slope_var, 0.0012)
        tau2_between = max(prior_v, 0.0015)

        teammate_obs: list[tuple[float, float]] = []
        other_obs: list[tuple[float, float]] = []
        for key, ps in self._all_stints.items():
            if key == exclude_key or ps.compound != compound or len(ps.ages) < 5:
                continue
            a = np.asarray(ps.ages, dtype=float)
            z = np.asarray(ps.z_vals, dtype=float)
            w = np.asarray(ps.weights, dtype=float)
            w_sum = float(w.sum())
            a_bar = float(np.dot(w, a) / w_sum)
            z_bar = float(np.dot(w, z) / w_sum)
            da = a - a_bar
            s_aa = float(np.dot(w, da * da))
            if s_aa < 12.0:
                continue
            b_hat = float(np.dot(w, da * (z - z_bar)) / s_aa)
            if not (-0.02 <= b_hat <= 0.30):
                continue
            slope_var = 1.0 / s_aa
            if (
                self.pooling_mode == "team_adaptive"
                and team_name is not None
                and ps.team_name == team_name
            ):
                teammate_obs.append((b_hat, slope_var))
            else:
                other_obs.append((b_hat, slope_var))

        prec_sum = 1.0 / max(tau2_between, 1e-6)
        weighted_sum = max(prior_m, 0.0) * prec_sum

        if self.pooling_mode == "flat":
            for b_hat, s_var in other_obs:
                eff_prec = 1.0 / (s_var + tau2_within)
                prec_sum += eff_prec
                weighted_sum += eff_prec * b_hat
            post_v = min(1.0 / prec_sum + tau2_within, prior_v)
            return weighted_sum / prec_sum, post_v

        # team_adaptive: tight teammate coupling + mismatch-adaptive field pooling.
        tau2_team = 0.35 * tau2_within
        tau2_other = 3.0 * tau2_within
        if len(other_obs) >= 3:
            f_prec = sum(1.0 / (sv + tau2_within) for _, sv in other_obs)
            f_mean = sum(bh / (sv + tau2_within) for bh, sv in other_obs) / f_prec
            f_var = 1.0 / f_prec
            z_mm = abs(f_mean - prior_m) / float(np.sqrt(max(prior_v + f_var, 1e-6)))
            if z_mm > 1.0:
                tau2_other = tau2_within * (1.0 + 2.0 / (1.0 + (z_mm - 1.0) ** 2))

        for b_hat, s_var in teammate_obs:
            eff_prec = 1.0 / (s_var + tau2_team)
            prec_sum += eff_prec
            weighted_sum += eff_prec * b_hat
        for b_hat, s_var in other_obs:
            eff_prec = 1.0 / (s_var + tau2_other)
            prec_sum += eff_prec
            weighted_sum += eff_prec * b_hat

        out_tau2 = tau2_team if teammate_obs else tau2_within
        post_v = min(1.0 / prec_sum + out_tau2, prior_v)
        return weighted_sum / prec_sum, post_v

    @staticmethod
    def _local_level(ps: _PoolStintSummary, slope_b: float, is_wet: bool) -> float:
        lvl = ps.z_vals[0] - slope_b * ps.ages[0]
        if is_wet:
            alpha = 0.80
            for k in range(1, len(ps.ages)):
                obs_lvl = ps.z_vals[k] - slope_b * ps.ages[k]
                gain = 1.0 if abs(obs_lvl - lvl) > 2.0 else alpha
                lvl = gain * obs_lvl + (1.0 - gain) * lvl
            return float(lvl)
        # Huber-clipped EMA on dry laps prevents single outlier laps from snapping lvl,
        # while 2 consecutive >2.0s shifts in the same direction confirm a true track-drying step.
        prev_jump_sign = 0
        for k in range(1, len(ps.ages)):
            obs_lvl = ps.z_vals[k] - slope_b * ps.ages[k]
            raw_diff = obs_lvl - lvl
            if abs(raw_diff) > 2.0:
                sign = 1 if raw_diff > 0.0 else -1
                if sign == prev_jump_sign:
                    lvl = obs_lvl
                    prev_jump_sign = 0
                    continue
                prev_jump_sign = sign
            else:
                prev_jump_sign = 0
            delta = float(np.clip(raw_diff, -0.75, 0.75))
            lvl += 0.35 * delta
        return float(lvl)

    def posterior(self, driver_number: int) -> tuple[np.ndarray, np.ndarray] | None:
        st = self._states.get(driver_number)
        if st is None or not st.clean_laps:
            return None
        key = (driver_number, st.stint_number)
        ps = self._all_stints.get(key)
        if ps is None or not ps.ages:
            return None

        slope_m, slope_v = self._pooled_compound_prior(
            st.compound,
            exclude_key=key,
            team_name=ps.team_name,
        )

        # Weakly informative base-pace prior centered on first observed clean lap
        a0 = ps.ages[0]
        alpha0 = ps.z_vals[0] - slope_m * a0
        prior_mean = np.array([alpha0, slope_m], dtype=float)
        prior_prec = np.diag([1.0 / 25.0, 1.0 / max(slope_v, 1e-6)])

        last_lap_num = st.last_lap.lap_number
        lam = self.priors.forgetting_lambda
        prec = prior_prec.copy()
        info = prior_prec @ prior_mean
        for idx, lap_num in enumerate(ps.lap_numbers):
            decay = lam ** max(last_lap_num - lap_num, 0)
            w = ps.weights[idx] * decay
            x = np.array([1.0, ps.ages[idx]], dtype=float)
            prec += w * np.outer(x, x)
            info += w * ps.z_vals[idx] * x

        cov = np.linalg.inv(prec)
        mean = cov @ info
        return mean, cov

    def stint_anchor(self, driver_number: int) -> tuple[float, float, np.ndarray] | None:
        """Return (local_level_alpha, clamped_slope_b, cov_mat) consistent with predict()."""
        st = self._states.get(driver_number)
        post = self.posterior(driver_number)
        if st is None or post is None:
            return None
        key = (driver_number, st.stint_number)
        ps = self._all_stints.get(key)
        if ps is None or not ps.ages:
            return None
        mean_vec, cov_mat = post
        is_wet = (st.compound in WET_COMPOUNDS) or (st.last_lap.rainfall > 0)
        slope_b = 0.0 if is_wet else float(np.clip(mean_vec[1], 0.0, 0.25))
        lvl = self._local_level(ps, slope_b, is_wet)
        return lvl, slope_b, cov_mat

    def predict(self, driver_number: int, horizon: int) -> Forecast | None:
        st = self._states.get(driver_number)
        post = self.posterior(driver_number)
        if st is None or post is None:
            return None
        key = (driver_number, st.stint_number)
        ps = self._all_stints.get(key)
        if ps is None or not ps.ages:
            return None
        mean_vec, cov_mat = post
        p = self.priors
        t0 = self._race_start_temp if self._race_start_temp is not None else st.last_lap.track_temp

        is_wet = (st.compound in WET_COMPOUNDS) or (st.last_lap.rainfall > 0)
        slope_b = 0.0 if is_wet else float(np.clip(mean_vec[1], 0.0, 0.25))
        lvl = self._local_level(ps, slope_b, is_wet)

        fut_lap = st.last_lap.lap_number + horizon
        fut_age = st.last_lap.tyre_age + horizon
        x = np.array([1.0, float(fut_age)], dtype=float)

        # gap_ahead_finish[t] == gap_ahead_start[t+1], so horizon h >= 1 decays by rho^(h-1).
        rho_pow = p.dirty_air_decay_rho ** max(horizon - 1, 0)
        air_term = (
            p.dirty_air_amp_s
            * float(np.exp(-st.last_lap.gap_ahead_finish / p.dirty_air_tau_s))
            * rho_pow
        )
        temp_term = p.track_temp_coef * (st.last_lap.track_temp - t0)
        pred_mean = float(
            lvl + slope_b * fut_age - p.fuel_burn_s_per_lap * fut_lap + air_term + temp_term
        )

        traffic_extra = (
            p.traffic_obs_var_extra * rho_pow if st.last_lap.gap_ahead_finish < 1.5 else 0.0
        )
        last_clean_lap = st.clean_laps[-1].lap_number
        drift_steps = max(fut_lap - last_clean_lap, horizon)
        pred_var = (
            float(x @ cov_mat @ x) + p.obs_var + drift_steps * p.drift_var_per_lap + traffic_extra
        )
        return Forecast(mean=pred_mean, std=float(np.sqrt(max(pred_var, 1e-4))))

    def predict_cumulative(self, driver_number: int, horizon: int) -> Forecast | None:
        st = self._states.get(driver_number)
        post = self.posterior(driver_number)
        if st is None or post is None:
            return None
        key = (driver_number, st.stint_number)
        ps = self._all_stints.get(key)
        if ps is None or not ps.ages:
            return None
        mean_vec, cov_mat = post
        p = self.priors
        t0 = self._race_start_temp if self._race_start_temp is not None else st.last_lap.track_temp

        is_wet = (st.compound in WET_COMPOUNDS) or (st.last_lap.rainfall > 0)
        slope_b = 0.0 if is_wet else float(np.clip(mean_vec[1], 0.0, 0.25))
        lvl = self._local_level(ps, slope_b, is_wet)

        x_sum = np.zeros(2, dtype=float)
        total_mean = 0.0
        traffic_var_sum = 0.0
        for h in range(1, horizon + 1):
            fut_lap = st.last_lap.lap_number + h
            fut_age = st.last_lap.tyre_age + h
            x = np.array([1.0, float(fut_age)], dtype=float)
            x_sum += x
            rho_pow = p.dirty_air_decay_rho ** max(h - 1, 0)
            air_term = (
                p.dirty_air_amp_s
                * float(np.exp(-st.last_lap.gap_ahead_finish / p.dirty_air_tau_s))
                * rho_pow
            )
            temp_term = p.track_temp_coef * (st.last_lap.track_temp - t0)
            total_mean += float(
                lvl + slope_b * fut_age - p.fuel_burn_s_per_lap * fut_lap + air_term + temp_term
            )
            if st.last_lap.gap_ahead_finish < 1.5:
                traffic_var_sum += p.traffic_obs_var_extra * rho_pow

        # Exact correlated parameter variance + independent obs noise + random-walk drift
        rw_var = p.drift_var_per_lap * (horizon * (horizon + 1) * (2 * horizon + 1) / 6.0)
        total_var = float(x_sum @ cov_mat @ x_sum) + horizon * p.obs_var + rw_var + traffic_var_sum
        return Forecast(mean=total_mean, std=float(np.sqrt(max(total_var, 1e-4))))


def _calibrate_baseline_horizon_stds(
    train_races: list[RaceData],
    priors: PriorParams,
    kind: str,
) -> dict[int, float]:
    horizons = (1, 3, 5, 10)
    errs: dict[int, list[float]] = {h: [] for h in horizons}
    for race in train_races:
        model: CausalForecaster = (
            FuelPersistenceForecaster(priors)
            if kind == "b0"
            else OnlineLocalLinearForecaster(priors)
        )
        model.reset(race.circuit)
        # Index future laps strictly for scoring (never passed to model)
        by_driver_lap = {(lp.driver_number, lp.lap_number): lp for lp in race.laps}
        for lp in race.laps:
            model.observe(lp)
            if not lp.is_clean:
                continue
            for h in horizons:
                fut = by_driver_lap.get((lp.driver_number, lp.lap_number + h))
                if fut is None or not fut.is_clean or fut.stint_number != lp.stint_number:
                    continue
                fc = model.predict(lp.driver_number, h)
                if fc is not None:
                    errs[h].append(fut.lap_duration - fc.mean)
    out: dict[int, float] = {}
    for h in horizons:
        arr = np.asarray(errs[h], dtype=float)
        if len(arr) >= 10:
            # Robust 99%-winsorized RMSE on training residuals gives B0/B1 a fair,
            # well-calibrated Gaussian scale unaffected by a single red-flag anomaly.
            cap = float(np.percentile(np.abs(arr), 99.0))
            trimmed = np.clip(arr, -cap, cap)
            out[h] = float(np.sqrt(np.mean(trimmed * trimmed)))
        else:
            out[h] = 0.6 + 0.08 * h
    return out
