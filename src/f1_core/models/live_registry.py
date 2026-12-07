"""Persisted live ML model loader for real-time StrategyEngine inference.

Loads SC-HAWKES from its lightweight JSON bundle (`sc_timing_model.json`) and lazily loads
or trains and caches `PriorParams`, `ML-1 HybridPaceBundle`, and `ML-2A/2B PitPolicyBundle`
to `outputs/live_ml_models.pkl` so server startup is sub-50ms once built.
"""

from __future__ import annotations

import math
import pickle
from dataclasses import dataclass
from pathlib import Path

from f1_core.core.types import RaceData
from f1_core.ingest.fastf1_backfill import DEFAULT_HIST_DIR
from f1_core.ingest.loader import load_race
from f1_core.ingest.manifest import discover_cached_races, discover_expanded_train_specs
from f1_core.models.dnf_hazard import fit_dnf_hazard_bundle
from f1_core.models.ml7_pace import DEFAULT_WEIGHTS_PATH, ML7PaceBundle
from f1_core.models.neural_research_v2 import DEFAULT_SET_WEIGHTS, SetTransformerV2Bundle
from f1_core.models.neural_research_v4 import (
    DEFAULT_META_JSON,
    DEFAULT_MID_GBDT_PKL,
    DEFAULT_MID_WEIGHTS,
    DEFAULT_PRE_GBDT_PKL,
    DEFAULT_PRE_WEIGHTS,
    PairwiseSetTransformerBundle,
)
from f1_core.models.overtake import OvertakeModelBundle
from f1_core.models.pace_bayes import PriorParams, fit_priors
from f1_core.models.pace_hybrid import HybridPaceBundle, fit_hybrid_residual_models
from f1_core.models.pit_policy import ALL_FEATURES, PitPolicyBundle
from f1_core.models.prerace_priors import fit_circuit_prerace_priors
from f1_core.models.sc_hazard import SCHazardModelBundle
from f1_core.models.sc_timing import (
    NeuralHawkesBundle,
    SCTimingModelBundle,
    fit_sc_timing_bundle,
    load_sc_timing_bundle,
    save_sc_timing_bundle,
)
from f1_core.sim.grid import SimCalibrationParams, SimModelBundle

DEFAULT_MODEL_CACHE_PATH = Path(__file__).resolve().parents[3] / "outputs" / "live_ml_models.pkl"


@dataclass(frozen=True)
class LiveMLModels:
    priors: PriorParams
    hybrid_bundle: HybridPaceBundle | None
    pit_policy: PitPolicyBundle | None
    sc_timing: SCTimingModelBundle | None
    ml7_bundle: ML7PaceBundle | None = None
    set_transformer: SetTransformerV2Bundle | None = None
    set_transformer_v4_mid: PairwiseSetTransformerBundle | None = None
    set_transformer_v4_pre: PairwiseSetTransformerBundle | None = None
    neural_hawkes: NeuralHawkesBundle | None = None


def _load_optional_v4_bundles() -> tuple[
    ML7PaceBundle | None,
    SetTransformerV2Bundle | None,
    PairwiseSetTransformerBundle | None,
    PairwiseSetTransformerBundle | None,
    NeuralHawkesBundle | None,
]:
    return (
        ML7PaceBundle.load(DEFAULT_WEIGHTS_PATH),
        SetTransformerV2Bundle.load(DEFAULT_SET_WEIGHTS),
        PairwiseSetTransformerBundle.load(
            DEFAULT_MID_WEIGHTS,
            meta_path=DEFAULT_META_JSON,
            meta_key="midrace",
            gbdt_path=DEFAULT_MID_GBDT_PKL,
        ),
        PairwiseSetTransformerBundle.load(
            DEFAULT_PRE_WEIGHTS,
            meta_path=DEFAULT_META_JSON,
            meta_key="prerace",
            gbdt_path=DEFAULT_PRE_GBDT_PKL,
        ),
        NeuralHawkesBundle.load(),
    )


def recency_weights(races: list[RaceData], lam: float) -> dict[int, float]:
    """Exponential season recency weights relative to 2024."""
    return {r.spec.session_key: float(math.exp(-lam * max(0, 2024 - r.spec.year))) for r in races}


def fit_expanded_v3_bundles(
    train_races: list[RaceData],
    data_dir: Path,
    *,
    pass_cb_weight: float = 0.5,
    pit_xgb_weight: float = 0.65,
    sim_cal: SimCalibrationParams | None = None,
) -> tuple[PriorParams, SimModelBundle]:
    """Fit CV-winning expanded v3 models strictly on supplied <=2024 training races."""
    priors = fit_priors(train_races)
    w_pit = recency_weights(train_races, 0.55)
    pit_b = PitPolicyBundle.fit_from_races(
        train_races,
        priors,
        race_weights=w_pit,
        data_dir=data_dir,
        pit_xgb_weight=pit_xgb_weight,
    )
    ge_races = [r for r in train_races if r.spec.year >= 2022]
    ov_b = OvertakeModelBundle.fit_from_races(
        ge_races if len(ge_races) >= 8 else train_races,
        priors,
        pass_cb_weight=pass_cb_weight,
    )
    sc_b = SCHazardModelBundle.fit_from_races(train_races, data_dir=data_dir, horizon=5)
    sc_t = fit_sc_timing_bundle(train_races)
    dnf_b = fit_dnf_hazard_bundle(train_races)
    ml7_b = ML7PaceBundle.load(DEFAULT_WEIGHTS_PATH) if DEFAULT_WEIGHTS_PATH.exists() else None
    pre_priors = fit_circuit_prerace_priors(DEFAULT_HIST_DIR, max_year=2024)
    nh_b = NeuralHawkesBundle.load()
    return priors, SimModelBundle(
        pit_policy=pit_b,
        overtake=ov_b,
        sc_hazard=sc_b,
        sc_timing=sc_t,
        dnf_hazard=dnf_b,
        sim_cal=sim_cal,
        ml7_pace=ml7_b,
        prerace_priors=pre_priors,
        neural_hawkes=nh_b,
    )


def build_and_save_live_models(
    *,
    data_dir: Path,
    bundles_dir: Path,
    cache_path: Path = DEFAULT_MODEL_CACHE_PATH,
) -> LiveMLModels:
    """Train all promoted real-time models on expanded <=2024 races and persist to disk."""
    exp_specs = discover_expanded_train_specs(data_dir, min_year=2018, max_year=2024)
    if exp_specs:
        train_races = [load_race(sp, data_dir) for sp in exp_specs]
    else:
        specs = discover_cached_races(data_dir, require_pits=False)
        train_races = [load_race(sp, data_dir) for sp in specs if sp.split == "train_2024"]
    if not train_races:
        raise RuntimeError(f"No <=2024 training races found in {data_dir}")

    priors = fit_priors(train_races)
    hybrid = fit_hybrid_residual_models(train_races, priors)
    w_pit = recency_weights(train_races, 0.55)
    pit_policy = PitPolicyBundle.fit_from_races(
        train_races,
        priors,
        race_weights=w_pit,
        data_dir=data_dir,
        pit_xgb_weight=0.65,
    )
    sc_timing = fit_sc_timing_bundle(train_races)

    save_sc_timing_bundle(sc_timing, bundles_dir / "sc_timing_model.json")
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    with cache_path.open("wb") as fh:
        pickle.dump(
            {
                "schema_version": 2,
                "priors": priors,
                "hybrid": hybrid,
                "pit_policy": pit_policy,
            },
            fh,
            protocol=pickle.HIGHEST_PROTOCOL,
        )
    ml7_bundle, set_bundle, set_v4_mid, set_v4_pre, nh_bundle = _load_optional_v4_bundles()
    return LiveMLModels(
        priors=priors,
        hybrid_bundle=hybrid,
        pit_policy=pit_policy,
        sc_timing=sc_timing,
        ml7_bundle=ml7_bundle,
        set_transformer=set_bundle,
        set_transformer_v4_mid=set_v4_mid,
        set_transformer_v4_pre=set_v4_pre,
        neural_hawkes=nh_bundle,
    )


def load_live_models(
    *,
    bundles_dir: Path,
    fallback_priors: PriorParams,
    cache_path: Path = DEFAULT_MODEL_CACHE_PATH,
) -> LiveMLModels:
    """Load persisted ML models if present on disk without blocking startup."""
    sc_path = bundles_dir / "sc_timing_model.json"
    sc_timing = load_sc_timing_bundle(sc_path) if sc_path.is_file() else None

    if cache_path.is_file():
        with cache_path.open("rb") as fh:
            payload = pickle.load(fh)  # noqa: S301
        pit_policy = payload.get("pit_policy")
        if pit_policy is not None and getattr(pit_policy.pit_model, "n_features_in_", 0) != len(
            ALL_FEATURES
        ):
            pit_policy = None
        ml7_bundle, set_bundle, set_v4_mid, set_v4_pre, nh_bundle = _load_optional_v4_bundles()
        return LiveMLModels(
            priors=payload["priors"],
            hybrid_bundle=payload["hybrid"],
            pit_policy=pit_policy,
            sc_timing=sc_timing,
            ml7_bundle=ml7_bundle,
            set_transformer=set_bundle,
            set_transformer_v4_mid=set_v4_mid,
            set_transformer_v4_pre=set_v4_pre,
            neural_hawkes=nh_bundle,
        )

    ml7_bundle, set_bundle, set_v4_mid, set_v4_pre, nh_bundle = _load_optional_v4_bundles()
    return LiveMLModels(
        priors=fallback_priors,
        hybrid_bundle=None,
        pit_policy=None,
        sc_timing=sc_timing,
        ml7_bundle=ml7_bundle,
        set_transformer=set_bundle,
        set_transformer_v4_mid=set_v4_mid,
        set_transformer_v4_pre=set_v4_pre,
        neural_hawkes=nh_bundle,
    )
