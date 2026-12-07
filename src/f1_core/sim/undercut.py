"""Strictly causal undercut battle extraction and probabilistic evaluation."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
from scipy.optimize import minimize
from scipy.special import expit
from scipy.stats import norm

from f1_core.core.events import LapEvent
from f1_core.core.penalties import CausalPenaltyTracker
from f1_core.core.types import DRY_COMPOUNDS, RaceData
from f1_core.ingest.loader import build_event_stream
from f1_core.ingest.practice import load_practice_priors
from f1_core.metrics import brier_score, cluster_bootstrap_binary_diff, ece_score, log_loss_score
from f1_core.models.pace_bayes import HierarchicalOnlineForecaster, PriorParams
from f1_core.models.pit_policy import DryCompound
from f1_core.sim.sim20 import (
    SimInitialGrid,
    SimModelBundle,
    build_sim_grid_at_lap,
    simulate_undercut_pair_probability,
)


@dataclass(frozen=True)
class UndercutCase:
    session_key: int
    year: int
    circuit: str
    split: str
    driver_b: int
    code_b: str
    driver_a: int
    code_a: str
    pit_lap_b: int
    pit_lap_a: int
    delta_laps: int
    pre_gap_s: float
    tyre_age_a: int
    tyre_age_b: int
    comp_a_old: str
    comp_b_old: str
    comp_b_new: str
    actual_post_gap_s: float
    succeeded: bool
    # Causal model outputs computed strictly at finish_ts(B, pit_lap_b)
    um1_pred_gap_mean: float
    um1_pred_gap_std: float
    um1_prob_raw: float
    has_rain: bool = False
    is_dry_compounds: bool = True


def extract_and_score_undercut_cases(
    races: list[RaceData],
    priors: PriorParams,
    max_pre_gap_s: float = 5.5,
    max_delta_laps: int = 4,
    data_dir: Path | None = None,
    use_penalties: bool = False,
    use_practice_priors: bool = False,
) -> list[UndercutCase]:
    """Replay each race causally and evaluate real green-flag undercut battles."""
    cases: list[UndercutCase] = []

    for race in races:
        lap_map = {(lp.driver_number, lp.lap_number): lp for lp in race.laps}
        pit_map = {(p.driver_number, p.lap_number): p for p in race.pits}

        # Find candidate pairs first (only structural event identification; predictions
        # are generated strictly during the forward causal replay below).
        candidates_by_trigger: dict[tuple[int, int], list[tuple[int, int]]] = {}
        for pit_b in race.pits:
            if pit_b.is_neutralized or pit_b.lap_number < 4:
                continue
            lap_b_t = lap_map.get((pit_b.driver_number, pit_b.lap_number))
            if lap_b_t is None or lap_b_t.is_neutralized:
                continue
            t = pit_b.lap_number

            # Look for any car A ahead of B within max_pre_gap_s on lap t
            # that pits on lap t+1..t+max_delta_laps under green flag.
            for pit_a in race.pits:
                if pit_a.driver_number == pit_b.driver_number or pit_a.is_neutralized:
                    continue
                delta = pit_a.lap_number - t
                if not (1 <= delta <= max_delta_laps):
                    continue
                lap_a_t = lap_map.get((pit_a.driver_number, t))
                if lap_a_t is None or lap_a_t.is_neutralized:
                    continue
                # Pre-pit gap measured at end of lap t-1 (before B enters pit lane on lap t!)
                lap_b_prev = lap_map.get((pit_b.driver_number, t - 1))
                lap_a_prev = lap_map.get((pit_a.driver_number, t - 1))
                if lap_b_prev is None or lap_a_prev is None:
                    continue
                pre_gap = lap_b_prev.finish_ts - lap_a_prev.finish_ts
                if not (0.05 <= pre_gap <= max_pre_gap_s):
                    continue

                # Check no neutralized laps for either car during [t, t+delta+1]
                eval_lap = t + delta + 1
                lap_b_post = lap_map.get((pit_b.driver_number, eval_lap))
                lap_a_post = lap_map.get((pit_a.driver_number, eval_lap))
                if lap_b_post is None or lap_a_post is None:
                    continue

                clean_window = True
                for ln in range(t, eval_lap + 1):
                    la = lap_map.get((pit_a.driver_number, ln))
                    lb = lap_map.get((pit_b.driver_number, ln))
                    if la is None or lb is None or la.is_neutralized or lb.is_neutralized:
                        clean_window = False
                        break
                    # Exclude double-stops inside the short window
                    if ln != t and (pit_b.driver_number, ln) in pit_map:
                        clean_window = False
                        break
                    if ln != pit_a.lap_number and (pit_a.driver_number, ln) in pit_map:
                        clean_window = False
                        break
                if not clean_window:
                    continue

                # Trigger causal prediction at end of lap t-1 (strictly BEFORE B pits on lap t!)
                candidates_by_trigger.setdefault((pit_b.driver_number, t - 1), []).append(
                    (pit_a.driver_number, pit_a.lap_number)
                )

        # Forward strictly causal replay of the race over the unified event stream
        model = HierarchicalOnlineForecaster(priors, pooling_mode="team_adaptive")
        model.reset(race.circuit)
        pen_tracker = CausalPenaltyTracker()
        prac = (
            load_practice_priors(race.spec, data_dir, priors)
            if (use_practice_priors and data_dir is not None)
            else None
        )
        stream = build_event_stream(race, data_dir if use_penalties else None)

        for ev in stream:
            pen_tracker.observe(ev)
            if not isinstance(ev, LapEvent):
                continue
            lp = ev.lap
            model.observe(lp)
            triggers = candidates_by_trigger.get((lp.driver_number, lp.lap_number))
            if triggers is None or len(triggers) == 0:
                continue

            dn_b = lp.driver_number
            t = lp.lap_number + 1  # Pit lap for B
            pit_b = pit_map[(dn_b, t)]
            post_b = model.posterior(dn_b)
            if post_b is None:
                continue

            for dn_a, pit_lap_a in triggers:
                post_a = model.posterior(dn_a)
                lap_a_prev = lap_map.get((dn_a, lp.lap_number))
                if post_a is None or lap_a_prev is None:
                    continue

                delta = pit_lap_a - t
                pre_gap = lp.finish_ts - lap_a_prev.finish_ts
                eval_lap = t + delta + 1
                lap_b_post = lap_map[(dn_b, eval_lap)]
                lap_a_post = lap_map[(dn_a, eval_lap)]
                actual_post_gap = lap_b_post.finish_ts - lap_a_post.finish_ts

                # Causal physics/posterior delta over the [t .. t+delta+1] window:
                # Both cars take 1 pit stop (fixed pit-lane time cancels out!).
                # Car B runs (delta+1) laps on NEW compound (ages 0..delta) vs
                # Car A runs delta laps on OLD tyres (ages age_A+1..age_A+delta) + 1 fresh out-lap.
                mean_a, cov_a = post_a
                mean_b, cov_b = post_b
                alpha_a, beta_a = float(mean_a[0]), float(mean_a[1])
                alpha_b, beta_b = float(mean_b[0]), float(mean_b[1])

                comp_off = (
                    prac.compound_offset_vs_medium
                    if prac is not None
                    else priors.compound_pace_offset_vs_medium
                )
                comp_shift_b = comp_off.get(pit_b.compound_after, 0.0) - comp_off.get(
                    lp.compound, 0.0
                )
                # New compound slope prior (with cross-car pooling strictly up to now!)
                new_slope_b, new_slope_b_var = model._pooled_compound_prior(
                    pit_b.compound_after, exclude_key=(dn_b, lp.stint_number + 1)
                )

                # Count exact laps in [t, t+delta+1] (total delta+2 laps):
                #   B: lap t (in-lap, old age_b+1), lap t+1 (out-lap, new age 0),
                #      laps t+2..t+delta+1 (delta normal laps on new tyre, ages 1..delta).
                #   A: laps t..t+delta-1 (delta normal laps on old tyre, ages age_a+1..age_a+delta),
                #      lap t+delta (in-lap, old age_a+delta+1), lap t+delta+1 (out-lap, new age 0).
                # Fuel burn and expected pit-lane/out-lap loss cancel across B and A;
                # stop and out-lap execution variance is propagated below.
                ages_b_new = np.arange(1, delta + 1, dtype=float)
                ages_a_old = np.arange(
                    lap_a_prev.tyre_age + 1, lap_a_prev.tyre_age + delta + 1, dtype=float
                )

                # Base pace diff over (delta + 1) non-identical laps (delta racing + 1 in-lap)
                time_b = (alpha_b + beta_b * (lp.tyre_age + 1)) + float(
                    np.sum((alpha_b + comp_shift_b) + new_slope_b * ages_b_new)
                )
                time_a = float(np.sum(alpha_a + beta_a * ages_a_old)) + (
                    alpha_a + beta_a * (lap_a_prev.tyre_age + delta + 1)
                )
                # Add strictly causal unserved time penalties to be served during pit stops.
                pen_diff = (
                    pen_tracker.unserved_seconds(dn_b) - pen_tracker.unserved_seconds(dn_a)
                    if use_penalties
                    else 0.0
                )
                pred_post_gap = pre_gap + (time_b - time_a) + pen_diff

                # Propagate uncertainty: posterior pace variance + new-compound slope variance +
                # 2 * stationary pit-stop variance + 2 * out-lap execution variance + lap noise.
                x_b_in = np.array([1.0, float(lp.tyre_age + 1)])
                x_b_base = np.array([float(delta), 0.0])
                x_a_tot = np.array(
                    [float(delta + 1), float(np.sum(ages_a_old) + lap_a_prev.tyre_age + delta + 1)]
                )
                var_pace_a = float(x_a_tot @ cov_a @ x_a_tot)
                var_pace_b = float((x_b_in + x_b_base) @ cov_b @ (x_b_in + x_b_base))
                var_new_slope = float((np.sum(ages_b_new) ** 2) * new_slope_b_var)
                var_stops = 2.0 * (priors.pit_stop_std**2) + 0.5 * (priors.out_lap_penalty_std**2)
                var_laps = 2.0 * (delta + 1) * priors.obs_var
                pred_std = float(
                    np.sqrt(
                        max(var_pace_a + var_pace_b + var_new_slope + var_stops + var_laps, 0.25)
                    )
                )

                prob_raw = float(norm.cdf(0.0, loc=pred_post_gap, scale=pred_std))

                cases.append(
                    UndercutCase(
                        session_key=race.spec.session_key,
                        year=race.spec.year,
                        circuit=race.spec.circuit,
                        split=race.spec.split,
                        driver_b=dn_b,
                        code_b=lp.driver_code,
                        driver_a=dn_a,
                        code_a=lap_a_prev.driver_code,
                        pit_lap_b=t,
                        pit_lap_a=pit_lap_a,
                        delta_laps=delta,
                        pre_gap_s=pre_gap,
                        tyre_age_a=lap_a_prev.tyre_age,
                        tyre_age_b=lp.tyre_age,
                        comp_a_old=lap_a_prev.compound,
                        comp_b_old=lp.compound,
                        comp_b_new=pit_b.compound_after,
                        actual_post_gap_s=actual_post_gap,
                        succeeded=(actual_post_gap < 0.0),
                        um1_pred_gap_mean=pred_post_gap,
                        um1_pred_gap_std=pred_std,
                        um1_prob_raw=prob_raw,
                        has_rain=race.has_rain,
                        is_dry_compounds=(
                            lap_a_prev.compound in DRY_COMPOUNDS
                            and lp.compound in DRY_COMPOUNDS
                            and pit_b.compound_after in DRY_COMPOUNDS
                        ),
                    )
                )

    return cases


@dataclass(frozen=True)
class LogisticModel:
    weights: np.ndarray
    bias: float
    means: np.ndarray
    stds: np.ndarray

    def predict_proba(self, x: np.ndarray) -> np.ndarray:
        z = ((x - self.means) / self.stds) @ self.weights + self.bias
        return np.asarray(expit(z), dtype=float)


def fit_logistic(x: np.ndarray, y: np.ndarray, l2: float = 1.0) -> LogisticModel:
    means = x.mean(axis=0)
    stds = np.where(x.std(axis=0) > 1e-6, x.std(axis=0), 1.0)
    xz = (x - means) / stds
    d = xz.shape[1]

    def loss(params: np.ndarray) -> float:
        w = params[:d]
        b = params[d]
        logits = xz @ w + b
        # Numerically stable binary cross-entropy + L2
        nll = np.mean(np.logaddexp(0.0, logits) - y * logits)
        return float(nll + 0.5 * l2 * np.dot(w, w) / max(len(y), 1))

    res = minimize(loss, np.zeros(d + 1), method="BFGS")
    return LogisticModel(weights=res.x[:d], bias=float(res.x[d]), means=means, stds=stds)


def _as_dry_compound(name: str) -> DryCompound:
    u = name.upper()
    if u == "SOFT":
        return "SOFT"
    if u == "MEDIUM":
        return "MEDIUM"
    return "HARD"


def _score_undercut_cases_sim20(
    races: list[RaceData],
    cases: list[UndercutCase],
    priors: PriorParams,
    models: SimModelBundle,
    *,
    data_dir: Path | None = None,
    n_rollouts: int = 200,
) -> tuple[np.ndarray, np.ndarray]:
    """Run coupled 20-car Monte Carlo simulation for each undercut case strictly causally."""
    race_by_key = {r.spec.session_key: r for r in races}
    grid_cache: dict[tuple[int, int, int], SimInitialGrid] = {}
    probs = np.empty(len(cases), dtype=float)
    gaps = np.empty(len(cases), dtype=float)

    for idx, case in enumerate(cases):
        race = race_by_key[case.session_key]
        dec_lap = case.pit_lap_b - 1
        cache_key = (case.session_key, case.driver_b, dec_lap)
        grid = grid_cache.get(cache_key)
        if grid is None:
            ov_rate = (
                models.overtake.circuit_pass_rates.get(
                    race.circuit, models.overtake.global_pass_rate
                )
                if models.overtake is not None
                else 0.08
            )
            sc_rate = (
                models.sc_hazard.circuit_sc_rates.get(race.circuit, models.sc_hazard.global_sc_rate)
                if models.sc_hazard is not None
                else 0.03
            )
            grid = build_sim_grid_at_lap(
                race,
                priors,
                decision_lap=dec_lap,
                target_driver=case.driver_b,
                data_dir=data_dir,
                circuit_overtake_rate=ov_rate,
                circuit_sc_rate=sc_rate,
                use_practice_priors=True,
            )
            grid_cache[cache_key] = grid

        dn_present = {c.driver_number for c in grid.cars}
        if (
            case.driver_b in dn_present
            and case.driver_a in dn_present
            and case.comp_b_new in DRY_COMPOUNDS
        ):
            p_sim, g_sim = simulate_undercut_pair_probability(
                grid,
                driver_b=case.driver_b,
                driver_a=case.driver_a,
                pit_lap_b=case.pit_lap_b,
                pit_lap_a=case.pit_lap_a,
                comp_b_new=_as_dry_compound(case.comp_b_new),
                comp_a_new=None,
                models=models,
                n_rollouts=n_rollouts,
                seed=19 + idx,
            )
            probs[idx] = p_sim
            gaps[idx] = g_sim
        else:
            probs[idx] = case.um1_prob_raw
            gaps[idx] = case.um1_pred_gap_mean
    return probs, gaps


def evaluate_undercut_benchmark(
    train_races: list[RaceData],
    eval_splits: dict[str, list[RaceData]],
    priors: PriorParams,
    *,
    data_dir: Path | None = None,
    sim_models: SimModelBundle | None = None,
    sim_rollouts: int = 200,
) -> dict[str, object]:
    """Settle undercut probability models (UB0, UM1, UM2_Sim20) across unseen splits and regimes."""
    train_cases = extract_and_score_undercut_cases(
        train_races, priors, data_dir=data_dir, use_penalties=True, use_practice_priors=True
    )
    if len(train_cases) < 5:
        return {"n_train": len(train_cases), "warning": "Insufficient training undercut pairs."}

    def _feat_ub0(cs: list[UndercutCase]) -> np.ndarray:
        return np.array(
            [[c.pre_gap_s, float(c.delta_laps), float(c.tyre_age_a)] for c in cs],
            dtype=float,
        )

    def _feat_um1(cs: list[UndercutCase]) -> np.ndarray:
        return np.array([[c.um1_pred_gap_mean, c.pre_gap_s] for c in cs], dtype=float)

    y_tr = np.array([1.0 if c.succeeded else 0.0 for c in train_cases], dtype=float)
    base_rate = float(np.mean(y_tr))
    ub0 = fit_logistic(_feat_ub0(train_cases), y_tr, l2=1.0)
    um1_cal = fit_logistic(_feat_um1(train_cases), y_tr, l2=1.0)

    def _summarize_subset(
        subset_cases: list[UndercutCase],
        p_sim_all: np.ndarray | None,
        g_sim_all: np.ndarray | None,
        mask_idx: list[int],
    ) -> dict[str, object]:
        if not subset_cases:
            return {"n": 0}
        y = np.array([1.0 if c.succeeded else 0.0 for c in subset_cases], dtype=float)
        clusters = [f"{c.year}_{c.circuit}_{c.session_key}" for c in subset_cases]
        p_base = np.full_like(y, base_rate)
        p_ub0 = ub0.predict_proba(_feat_ub0(subset_cases))
        p_um1_raw = np.array([c.um1_prob_raw for c in subset_cases], dtype=float)
        p_um1_cal = um1_cal.predict_proba(_feat_um1(subset_cases))
        um1_gap_mae = float(
            np.mean([abs(c.actual_post_gap_s - c.um1_pred_gap_mean) for c in subset_cases])
        )

        def _m(p: np.ndarray) -> dict[str, float]:
            return {
                "n": float(len(y)),
                "brier": brier_score(y, p),
                "logloss": log_loss_score(y, p),
                "ece": ece_score(y, p),
                "accuracy": float(np.mean((p >= 0.5) == (y >= 0.5))),
            }

        models_out: dict[str, dict[str, float]] = {
            "BaseRate": _m(p_base),
            "UB0_LogisticPreGap": _m(p_ub0),
            "UM1_CausalPhysicsRaw": _m(p_um1_raw),
            "UM1_CausalPhysicsCalibrated": _m(p_um1_cal),
        }
        out: dict[str, object] = {
            "n": len(subset_cases),
            "success_rate": float(np.mean(y)),
            "um1_gap_mae_s": um1_gap_mae,
            "models": models_out,
            "boot_um1_cal_minus_ub0": cluster_bootstrap_binary_diff(clusters, y, p_um1_cal, p_ub0),
            "boot_um1_raw_minus_ub0": cluster_bootstrap_binary_diff(clusters, y, p_um1_raw, p_ub0),
        }
        if p_sim_all is not None and g_sim_all is not None:
            p_sim = p_sim_all[mask_idx]
            g_sim = g_sim_all[mask_idx]
            models_out["UM2_Sim20Coupled"] = _m(p_sim)
            out["um2_gap_mae_s"] = float(
                np.mean(
                    [abs(c.actual_post_gap_s - float(g_sim[i])) for i, c in enumerate(subset_cases)]
                )
            )
            out["boot_um2_minus_ub0"] = cluster_bootstrap_binary_diff(clusters, y, p_sim, p_ub0)
            out["boot_um2_minus_um1_raw"] = cluster_bootstrap_binary_diff(
                clusters, y, p_sim, p_um1_raw
            )
        return out

    splits_out: dict[str, object] = {}
    all_eval_cases: list[UndercutCase] = []
    all_p_sim: list[np.ndarray] = []
    all_g_sim: list[np.ndarray] = []

    for sp_name, races in eval_splits.items():
        te_cases = extract_and_score_undercut_cases(
            races, priors, data_dir=data_dir, use_penalties=True, use_practice_priors=True
        )
        p_sim: np.ndarray | None = None
        g_sim: np.ndarray | None = None
        if sim_models is not None and te_cases:
            p_sim, g_sim = _score_undercut_cases_sim20(
                races, te_cases, priors, sim_models, data_dir=data_dir, n_rollouts=sim_rollouts
            )
            all_p_sim.append(p_sim)
            all_g_sim.append(g_sim)
        all_eval_cases.extend(te_cases)

        all_idx = list(range(len(te_cases)))
        dry_idx = [i for i, c in enumerate(te_cases) if c.is_dry_compounds and not c.has_rain]
        wet_idx = [i for i, c in enumerate(te_cases) if not (c.is_dry_compounds and not c.has_rain)]
        splits_out[sp_name] = {
            "overall": _summarize_subset(te_cases, p_sim, g_sim, all_idx),
            "dry_only": _summarize_subset([te_cases[i] for i in dry_idx], p_sim, g_sim, dry_idx),
            "wet_or_mixed": _summarize_subset(
                [te_cases[i] for i in wet_idx], p_sim, g_sim, wet_idx
            ),
        }

    if len(eval_splits) > 1 and all_eval_cases:
        comb_p = np.concatenate(all_p_sim) if all_p_sim else None
        comb_g = np.concatenate(all_g_sim) if all_g_sim else None
        all_idx = list(range(len(all_eval_cases)))
        dry_idx = [i for i, c in enumerate(all_eval_cases) if c.is_dry_compounds and not c.has_rain]
        wet_idx = [
            i for i, c in enumerate(all_eval_cases) if not (c.is_dry_compounds and not c.has_rain)
        ]
        splits_out["combined_unseen"] = {
            "overall": _summarize_subset(all_eval_cases, comb_p, comb_g, all_idx),
            "dry_only": _summarize_subset(
                [all_eval_cases[i] for i in dry_idx], comb_p, comb_g, dry_idx
            ),
            "wet_or_mixed": _summarize_subset(
                [all_eval_cases[i] for i in wet_idx], comb_p, comb_g, wet_idx
            ),
        }

    return {
        "n_train": len(train_cases),
        "train_success_rate": base_rate,
        "sim_rollouts": sim_rollouts if sim_models is not None else 0,
        "splits": splits_out,
    }
