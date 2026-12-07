"""Optional PyO3 Rust accelerator wrapper with Pydantic v2 validation boundaries."""

from __future__ import annotations

import importlib
import json
import time
from typing import Protocol, cast

from pydantic import TypeAdapter

from f1_core.models.pit_policy import DryCompound
from f1_core.models.serialize import serialize_sim_models_json
from f1_core.sim.grid import (
    JointStrategyOption,
    LiveRaceFieldForecast,
    NashPitDuelResult,
    PitWindowRegretCurve,
    SimInitialGrid,
    SimModelBundle,
    SimPerturbation,
    SimRolloutSummary,
    TargetPitAction,
)

_JOINT_LIST_ADAPTER: TypeAdapter[list[JointStrategyOption]] = TypeAdapter(list[JointStrategyOption])


class _RustSimModule(Protocol):
    def simulate_action_json(
        self,
        grid_json: str,
        action_json: str,
        n_rollouts: int = 1000,
        seed: int = 42,
        pert_json: str | None = None,
        models_json: str | None = None,
    ) -> str: ...

    def sweep_pit_window_json(
        self,
        grid_json: str,
        driver_number: int,
        candidate_laps_json: str,
        next_compound: str,
        actual_pit_lap: int | None = None,
        pert_json: str | None = None,
        n_rollouts: int = 1000,
        seed: int = 42,
        include_sensitivity: bool = True,
        models_json: str | None = None,
    ) -> str: ...

    def sweep_joint_strategies_json(
        self,
        grid_json: str,
        driver_number: int,
        stop1_laps_json: str,
        stop1_compounds_json: str,
        stop2_laps_json: str | None = None,
        stop2_compounds_json: str | None = None,
        pert_json: str | None = None,
        n_rollouts: int = 300,
        seed: int = 42,
        top_k: int = 8,
        models_json: str | None = None,
    ) -> str: ...

    def solve_nash_pit_duel_json(
        self,
        grid_json: str,
        ego_driver_number: int,
        rival_driver_number: int,
        candidate_laps_json: str,
        next_compound: str,
        pert_json: str | None = None,
        n_rollouts: int = 200,
        seed: int = 42,
        models_json: str | None = None,
    ) -> str: ...

    def forecast_live_field_json(
        self,
        grid_json: str,
        pert_json: str | None = None,
        n_rollouts: int = 400,
        seed: int = 42,
        models_json: str | None = None,
    ) -> str: ...

    def eval_models_probe_json(
        self,
        models_json: str,
        x_pit_json: str,
        x_cm_json: str,
        x_ov_json: str,
        x_sc_json: str,
    ) -> str: ...


def _load_rust_module() -> _RustSimModule | None:
    try:
        mod = importlib.import_module("f1_core_sim")
    except ImportError:
        return None
    if not hasattr(mod, "simulate_action_json"):
        return None
    return cast(_RustSimModule, mod)


def is_rust_available() -> bool:
    """Return True when the native PyO3 f1_core_sim wheel is installed."""
    return _load_rust_module() is not None


def _pert_to_json(perturbation: SimPerturbation | None) -> str | None:
    if perturbation is None:
        return None
    return json.dumps(
        {
            "compound_offset_shift_s": perturbation.compound_offset_shift_s,
            "sc_hazard_multiplier": perturbation.sc_hazard_multiplier,
            "rival_pit_multiplier": perturbation.rival_pit_multiplier,
            "stop_std_multiplier": perturbation.stop_std_multiplier,
        }
    )


def _models_to_json(models: SimModelBundle | None) -> str | None:
    if models is None or (
        models.pit_policy is None and models.overtake is None and models.sc_hazard is None
    ):
        return None
    return serialize_sim_models_json(models)


def eval_models_probe_rust(
    models: SimModelBundle,
    x_pit: list[list[float]],
    x_cm: list[list[float]],
    x_ov: list[list[float]],
    x_sc: list[list[float]],
) -> dict[str, object]:
    """Evaluate serialized causal ML models in Rust for parity verification."""
    mod = _load_rust_module()
    if mod is None:
        raise RuntimeError("f1_core_sim native extension is not built/installed")
    raw = mod.eval_models_probe_json(
        serialize_sim_models_json(models),
        json.dumps(x_pit),
        json.dumps(x_cm),
        json.dumps(x_ov),
        json.dumps(x_sc),
    )
    return cast(dict[str, object], json.loads(raw))


def simulate_action_rust(
    grid: SimInitialGrid,
    action: TargetPitAction,
    *,
    models: SimModelBundle | None = None,
    n_rollouts: int = 1000,
    seed: int = 42,
    perturbation: SimPerturbation | None = None,
) -> SimRolloutSummary:
    """Execute coupled 20-car Monte Carlo action evaluation in native Rust."""
    mod = _load_rust_module()
    if mod is None:
        raise RuntimeError("f1_core_sim native extension is not built/installed")
    raw = mod.simulate_action_json(
        grid.model_dump_json(),
        action.model_dump_json(),
        n_rollouts=n_rollouts,
        seed=seed,
        pert_json=_pert_to_json(perturbation),
        models_json=_models_to_json(models),
    )
    return SimRolloutSummary.model_validate_json(raw)


def sweep_pit_window_rust(
    grid: SimInitialGrid,
    driver_number: int,
    candidate_pit_laps: list[int | None],
    next_compound: DryCompound,
    *,
    actual_pit_lap: int | None = None,
    models: SimModelBundle | None = None,
    n_rollouts: int = 1000,
    seed: int = 42,
    include_sensitivity: bool = True,
    perturbation: SimPerturbation | None = None,
) -> PitWindowRegretCurve:
    """Execute CRN pit-window sweep + sensitivity decomposition in native Rust."""
    mod = _load_rust_module()
    if mod is None:
        raise RuntimeError("f1_core_sim native extension is not built/installed")
    raw = mod.sweep_pit_window_json(
        grid.model_dump_json(),
        driver_number,
        json.dumps(candidate_pit_laps),
        next_compound,
        actual_pit_lap=actual_pit_lap,
        pert_json=_pert_to_json(perturbation),
        n_rollouts=n_rollouts,
        seed=seed,
        include_sensitivity=include_sensitivity,
        models_json=_models_to_json(models),
    )
    return PitWindowRegretCurve.model_validate_json(raw)


def sweep_joint_rust(
    grid: SimInitialGrid,
    driver_number: int,
    stop1_laps: list[int],
    stop1_compounds: list[DryCompound],
    stop2_laps: list[int] | None = None,
    stop2_compounds: list[DryCompound] | None = None,
    *,
    models: SimModelBundle | None = None,
    models_json_override: str | None = None,
    n_rollouts: int = 300,
    seed: int = 42,
    top_k: int = 8,
    perturbation: SimPerturbation | None = None,
) -> list[JointStrategyOption]:
    """Execute FIA-compliant 1-stop vs 2-stop joint sweep in native Rust."""
    mod = _load_rust_module()
    if mod is None:
        raise RuntimeError("f1_core_sim native extension is not built/installed")
    raw = mod.sweep_joint_strategies_json(
        grid.model_dump_json(),
        driver_number,
        json.dumps(stop1_laps),
        json.dumps(list(stop1_compounds)),
        stop2_laps_json=json.dumps(stop2_laps) if stop2_laps is not None else None,
        stop2_compounds_json=(
            json.dumps(list(stop2_compounds)) if stop2_compounds is not None else None
        ),
        pert_json=_pert_to_json(perturbation),
        n_rollouts=n_rollouts,
        seed=seed,
        top_k=top_k,
        models_json=models_json_override
        if models_json_override is not None
        else _models_to_json(models),
    )
    return _JOINT_LIST_ADAPTER.validate_json(raw)


def solve_nash_pit_duel_rust(
    grid: SimInitialGrid,
    ego_driver_number: int,
    rival_driver_number: int,
    candidate_pit_laps: list[int | None],
    next_compound: DryCompound = "HARD",
    *,
    models: SimModelBundle | None = None,
    n_rollouts: int = 200,
    seed: int = 42,
    perturbation: SimPerturbation | None = None,
) -> NashPitDuelResult:
    """Solve coupled 20-car Stackelberg/Nash/Cooperative 2-car pit duel in native Rust."""
    mod = _load_rust_module()
    if mod is None:
        raise RuntimeError("f1_core_sim native extension is not built/installed")
    raw = mod.solve_nash_pit_duel_json(
        grid.model_dump_json(),
        ego_driver_number,
        rival_driver_number,
        json.dumps(candidate_pit_laps),
        next_compound,
        pert_json=_pert_to_json(perturbation),
        n_rollouts=n_rollouts,
        seed=seed,
        models_json=_models_to_json(models),
    )
    return NashPitDuelResult.model_validate_json(raw)


def forecast_live_field_rust(
    grid: SimInitialGrid,
    *,
    models: SimModelBundle | None = None,
    models_json_override: str | None = None,
    n_rollouts: int = 400,
    seed: int = 42,
    perturbation: SimPerturbation | None = None,
) -> LiveRaceFieldForecast:
    """Run coupled 20-car mid-race full Grand Prix win & finish forecast in native Rust."""
    mod = _load_rust_module()
    if mod is None:
        raise RuntimeError("f1_core_sim native extension is not built/installed")
    t0 = time.perf_counter()
    raw = mod.forecast_live_field_json(
        grid.model_dump_json(),
        pert_json=_pert_to_json(perturbation),
        n_rollouts=n_rollouts,
        seed=seed,
        models_json=models_json_override
        if models_json_override is not None
        else _models_to_json(models),
    )
    dt_ms = round((time.perf_counter() - t0) * 1000.0, 2)
    fc = LiveRaceFieldForecast.model_validate_json(raw)
    return fc.model_copy(update={"runtime_ms": dt_ms})
