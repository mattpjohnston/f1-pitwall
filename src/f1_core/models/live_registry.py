"""Persisted live ML model loader for real-time StrategyEngine inference.

Loads SC-HAWKES from its lightweight JSON bundle (`sc_timing_model.json`) and lazily loads
or trains and caches `PriorParams`, `ML-1 HybridPaceBundle`, and `ML-2A/2B PitPolicyBundle`
to `outputs/live_ml_models.pkl` so server startup is sub-50ms once built.
"""

from __future__ import annotations

import pickle
from dataclasses import dataclass
from pathlib import Path

from f1_core.ingest.loader import load_race
from f1_core.ingest.manifest import discover_cached_races
from f1_core.models.pace_bayes import PriorParams, fit_priors
from f1_core.models.pace_hybrid import HybridPaceBundle, fit_hybrid_residual_models
from f1_core.models.pit_policy import ALL_FEATURES, PitPolicyBundle
from f1_core.models.sc_timing import (
    SCTimingModelBundle,
    fit_and_benchmark_sc_timing,
    load_sc_timing_bundle,
    save_sc_timing_bundle,
)

DEFAULT_MODEL_CACHE_PATH = Path(__file__).resolve().parents[3] / "outputs" / "live_ml_models.pkl"


@dataclass(frozen=True)
class LiveMLModels:
    priors: PriorParams
    hybrid_bundle: HybridPaceBundle | None
    pit_policy: PitPolicyBundle | None
    sc_timing: SCTimingModelBundle | None


def build_and_save_live_models(
    *,
    data_dir: Path,
    bundles_dir: Path,
    cache_path: Path = DEFAULT_MODEL_CACHE_PATH,
) -> LiveMLModels:
    """Train all promoted real-time models on 2023-2024 races and persist to disk."""
    specs = discover_cached_races(data_dir, require_pits=False)
    all_races = [load_race(sp, data_dir) for sp in specs]
    train_races = [r for r in all_races if r.spec.split == "train_2024"]
    if not train_races:
        raise RuntimeError(f"No train_2024 races found in {data_dir}")

    priors = fit_priors(train_races)
    hybrid = fit_hybrid_residual_models(train_races, priors)
    pit_policy = PitPolicyBundle.fit_from_races(train_races, priors, data_dir=data_dir)
    sc_timing, _report = fit_and_benchmark_sc_timing(all_races)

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
    return LiveMLModels(
        priors=priors,
        hybrid_bundle=hybrid,
        pit_policy=pit_policy,
        sc_timing=sc_timing,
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
        return LiveMLModels(
            priors=payload["priors"],
            hybrid_bundle=payload["hybrid"],
            pit_policy=pit_policy,
            sc_timing=sc_timing,
        )

    return LiveMLModels(
        priors=fallback_priors,
        hybrid_bundle=None,
        pit_policy=None,
        sc_timing=sc_timing,
    )
