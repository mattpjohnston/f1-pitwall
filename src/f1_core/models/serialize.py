"""Compact deterministic JSON serialization for fitted causal F1 simulation models."""

from __future__ import annotations

import json
import math
import tempfile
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


def _export_xgb_tree_nodes(tree_obj: dict[str, Any]) -> list[dict[str, float | int | bool]]:
    lc = tree_obj["left_children"]
    rc = tree_obj["right_children"]
    si = tree_obj["split_indices"]
    sc = tree_obj["split_conditions"]
    dl = tree_obj["default_left"]
    nodes: list[dict[str, float | int | bool]] = []
    for idx in range(len(lc)):
        is_leaf = int(lc[idx]) == -1
        nodes.append(
            {
                "value": float(sc[idx]) if is_leaf else 0.0,
                "feature_idx": 0 if is_leaf else int(si[idx]),
                "threshold": 0.0 if is_leaf else float(sc[idx]),
                "left": 0 if is_leaf else int(lc[idx]),
                "right": 0 if is_leaf else int(rc[idx]),
                "is_leaf": is_leaf,
                "missing_left": bool(dl[idx]),
            }
        )
    return nodes


def export_xgboost_gbdt(model: Any, *, multiclass: bool = False) -> dict[str, Any]:  # noqa: ANN401
    """Serialize an XGBClassifier into SerializedHgbdt JSON with strict_lt=True."""
    raw = json.loads(model.get_booster().save_raw("json"))
    bs_str = str(raw["learner"]["learner_model_param"]["base_score"]).strip()
    bs_parsed = json.loads(bs_str) if bs_str.startswith("[") else [float(bs_str)]
    trees = raw["learner"]["gradient_booster"]["model"]["trees"]
    classes = [int(c) for c in getattr(model, "classes_", [0, 1] if not multiclass else [0, 1, 2])]
    if not multiclass:
        p0 = min(max(float(bs_parsed[0]), 1e-7), 1.0 - 1e-7)
        baseline = [float(math.log(p0 / (1.0 - p0)))]
        iterations = [[_export_xgb_tree_nodes(tr)] for tr in trees]
    else:
        baseline = [float(v) for v in bs_parsed]
        tree_info = [int(k) for k in raw["learner"]["gradient_booster"]["model"]["tree_info"]]
        n_classes = len(classes)
        iterations = []
        n_iters = len(trees) // max(n_classes, 1)
        for it in range(n_iters):
            per_cls: list[list[dict[str, float | int | bool]]] = [[] for _ in range(n_classes)]
            base = it * n_classes
            for j in range(n_classes):
                ti = base + j
                cls_idx = tree_info[ti] if ti < len(tree_info) else j
                per_cls[cls_idx] = _export_xgb_tree_nodes(trees[ti])
            iterations.append(per_cls)
    return {
        "baseline": baseline,
        "classes": classes,
        "iterations": iterations,
        "strict_lt": True,
    }


def export_catboost_forest(model: Any) -> dict[str, Any]:  # noqa: ANN401
    """Serialize a CatBoostClassifier into compact oblivious-tree JSON for Rust/WASM."""
    with tempfile.NamedTemporaryFile(suffix=".json") as tmp:
        model.save_model(tmp.name, format="json")
        raw = json.loads(Path(tmp.name).read_text(encoding="utf-8"))
    sb = raw.get("scale_and_bias") or [1.0, [0.0]]
    sb0 = sb[0]
    scale = float(sb0[0] if isinstance(sb0, list) else sb0)
    bias_raw = sb[1]
    bias = [float(v) for v in bias_raw] if isinstance(bias_raw, list) else [float(bias_raw)]
    classes = [int(c) for c in getattr(model, "classes_", [0, 1])]
    trees: list[dict[str, Any]] = []
    for tr in raw.get("oblivious_trees") or []:
        splits = [
            {
                "feature_idx": int(sp["float_feature_index"]),
                "threshold": float(sp["border"]),
            }
            for sp in (tr.get("splits") or [])
        ]
        leaves = [float(v) for v in (tr.get("leaf_values") or [])]
        trees.append({"splits": splits, "leaves": leaves})
    return {
        "scale": scale,
        "bias": bias,
        "classes": classes,
        "trees": trees,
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
    """Serialize calibrated PM2, CM1, OM1, DB0, SCB1, and optional CatBoost forests into JSON."""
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
        if pp.pit_cb_model is not None and pp.pit_cb_weight > 0.0:
            payload["pm2_cb"] = {
                "forest": export_catboost_forest(pp.pit_cb_model),
                "logit_scale": float(pp.pit_cb_logit_scale),
                "logit_bias": float(pp.pit_cb_logit_bias),
            }
            payload["pm2_cb_weight"] = float(pp.pit_cb_weight)
        if pp.pit_xgb_model is not None and pp.pit_xgb_weight > 0.0:
            payload["pm2_xgb"] = {
                "gbdt": export_xgboost_gbdt(pp.pit_xgb_model, multiclass=False),
                "logit_scale": float(pp.pit_xgb_logit_scale),
                "logit_bias": float(pp.pit_xgb_logit_bias),
            }
            payload["pm2_xgb_weight"] = float(pp.pit_xgb_weight)
        if pp.compound_cb_model is not None and pp.compound_cb_weight > 0.0:
            payload["cm1_cb"] = {
                "forest": export_catboost_forest(pp.compound_cb_model),
                "temperature": float(pp.compound_cb_temperature),
            }
            payload["cm1_cb_weight"] = float(pp.compound_cb_weight)
        if pp.compound_xgb_model is not None and pp.compound_xgb_weight > 0.0:
            payload["cm1_xgb"] = {
                "gbdt": export_xgboost_gbdt(pp.compound_xgb_model, multiclass=True),
                "temperature": float(pp.compound_xgb_temperature),
            }
            payload["cm1_xgb_weight"] = float(pp.compound_xgb_weight)
    if models.overtake is not None:
        ov = models.overtake
        payload["om1"] = {
            "gbdt": _export_hgbdt_classifier(ov.pass_model),
            "logit_scale": float(ov.pass_logit_scale),
            "logit_bias": float(ov.pass_logit_bias),
        }
        if ov.pass_cb_model is not None and ov.pass_cb_weight > 0.0:
            payload["om1_cb"] = {
                "forest": export_catboost_forest(ov.pass_cb_model),
                "logit_scale": float(ov.pass_cb_logit_scale),
                "logit_bias": float(ov.pass_cb_logit_bias),
            }
            payload["om1_cb_weight"] = float(ov.pass_cb_weight)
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
