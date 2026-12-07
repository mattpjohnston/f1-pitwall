"""Compact deterministic JSON serialization for fitted causal F1 simulation models."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Protocol

import numpy as np
from numpy.typing import NDArray
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.pipeline import Pipeline

from f1_core.sim.grid import SimModelBundle


class _TreePredictor(Protocol):
    nodes: NDArray[Any]


def _export_tree_nodes(predictor: _TreePredictor) -> list[dict[str, float | int | bool]]:
    nodes = predictor.nodes
    exported: list[dict[str, float | int | bool]] = []
    for row in nodes:
        exported.append(
            {
                "value": float(row["value"]),
                "feature_idx": int(row["feature_idx"]),
                "threshold": float(row["num_threshold"]),
                "left": int(row["left"]),
                "right": int(row["right"]),
                "is_leaf": bool(row["is_leaf"]),
                "missing_left": bool(row["missing_go_to_left"]),
            }
        )
    return exported


def _export_hgbdt_classifier(model: HistGradientBoostingClassifier) -> dict[str, Any]:
    baseline = np.asarray(model._baseline_prediction, dtype=float).reshape(-1).tolist()
    iterations: list[list[list[dict[str, Any]]]] = []
    for iter_trees in model._predictors:
        iterations.append([_export_tree_nodes(pred) for pred in iter_trees])
    return {
        "baseline": [float(v) for v in baseline],
        "classes": [int(c) for c in model.classes_],
        "iterations": iterations,
    }


def _export_scaler_linear(pipeline: Pipeline, model_step_name: str) -> dict[str, Any]:
    scaler = pipeline.named_steps["scale"]
    reg = pipeline.named_steps[model_step_name]
    coef = np.asarray(reg.coef_, dtype=float).reshape(-1)
    intercept_arr = np.asarray(reg.intercept_, dtype=float).reshape(-1)
    return {
        "mean": [float(v) for v in scaler.mean_],
        "scale": [float(v) for v in scaler.scale_],
        "coef": [float(v) for v in coef],
        "intercept": float(intercept_arr[0]),
    }


def serialize_sim_models(models: SimModelBundle) -> dict[str, Any]:
    """Serialize calibrated PM2, CM1, OM1, DB0, and SCB1 parameters into plain JSON."""
    payload: dict[str, Any] = {"schema_version": "1.0.0"}
    if models.pit_policy is not None:
        pp = models.pit_policy
        payload["pm2"] = {
            "gbdt": _export_hgbdt_classifier(pp.pit_model),
            "logit_scale": float(pp.pit_logit_scale),
            "logit_bias": float(pp.pit_logit_bias),
        }
        payload["cm1"] = {
            "gbdt": _export_hgbdt_classifier(pp.compound_model),
            "temperature": float(pp.compound_temperature),
        }
    if models.overtake is not None:
        ov = models.overtake
        payload["om1"] = {
            "gbdt": _export_hgbdt_classifier(ov.pass_model),
            "logit_scale": float(ov.pass_logit_scale),
            "logit_bias": float(ov.pass_logit_bias),
        }
        payload["db0"] = _export_scaler_linear(ov.delay_baseline, "reg")
    if models.sc_hazard is not None:
        sc = models.sc_hazard
        payload["scb1"] = {
            **_export_scaler_linear(sc.baseline_logistic, "clf"),
            "horizon": int(sc.horizon),
        }
    if models.sc_timing is not None:
        sct = models.sc_timing
        payload["sc_hawkes"] = {
            "global_lap_rate": float(sct.global_lap_rate),
            "mean": [float(v) for v in sct.scaler_mean],
            "scale": [float(v) for v in sct.scaler_scale],
            "coef": [float(v) for v in sct.coef],
            "intercept": float(sct.intercept),
            "restart_decay_tau": float(sct.restart_decay_tau),
        }
    if models.dnf_hazard is not None:
        payload["p_sc_given_dnf"] = float(models.dnf_hazard.p_sc_given_dnf)
    if models.sim_cal is not None:
        payload["sim_cal"] = models.sim_cal.model_dump()
    return payload


def serialize_sim_models_json(models: SimModelBundle) -> str:
    """Serialize simulation models into compact JSON string for Rust/WASM."""
    return json.dumps(serialize_sim_models(models), separators=(",", ":"))


def write_sim_models_json(models: SimModelBundle, out_path: Path) -> Path:
    """Write canonical `sim_models.json` for browser Rust/WASM parity."""
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(serialize_sim_models_json(models), encoding="utf-8")
    return out_path
