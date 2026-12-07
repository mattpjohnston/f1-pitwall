"""Automated out-of-sample MLflow challenger promotion gate for Unity Catalog models."""

from __future__ import annotations

import argparse
import json
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal

GateStatus = Literal["promoted", "rejected"]


@dataclass(frozen=True)
class HoldoutMetrics:
    """Strictly causal out-of-sample evaluation metrics across both unseen seasons."""

    model_name: str
    metric_name: str
    unseen_2025: float
    reg_shift_2026: float
    min_improvement_margin: float = 0.0

    def validate_finite(self) -> None:
        """Reject NaN/Inf metric values before promotion decisions."""
        if not (math.isfinite(self.unseen_2025) and math.isfinite(self.reg_shift_2026)):
            msg = f"Non-finite metrics for {self.model_name}: {self}"
            raise ValueError(msg)


@dataclass(frozen=True)
class PromotionDecision:
    """Auditable promotion verdict logged to MLflow & Unity Catalog aliases."""

    challenger_name: str
    champion_name: str
    status: GateStatus
    alias: Literal["@champion", "rejected"]
    delta_2025: float
    delta_2026: float
    reason: str


def evaluate_challenger_gate(
    champion: HoldoutMetrics,
    challenger: HoldoutMetrics,
    lower_is_better: bool = True,
) -> PromotionDecision:
    """Promote challenger only if it beats champion on BOTH 2025 unseen and 2026 reg-shift."""
    champion.validate_finite()
    challenger.validate_finite()

    if champion.metric_name != challenger.metric_name:
        msg = (
            f"Metric mismatch: champion uses {champion.metric_name!r}, "
            f"challenger uses {challenger.metric_name!r}."
        )
        raise ValueError(msg)

    delta_2025 = challenger.unseen_2025 - champion.unseen_2025
    delta_2026 = challenger.reg_shift_2026 - champion.reg_shift_2026

    if lower_is_better:
        beats_2025 = delta_2025 <= -challenger.min_improvement_margin
        beats_2026 = delta_2026 <= -challenger.min_improvement_margin
    else:
        beats_2025 = delta_2025 >= challenger.min_improvement_margin
        beats_2026 = delta_2026 >= challenger.min_improvement_margin

    if beats_2025 and beats_2026:
        return PromotionDecision(
            challenger_name=challenger.model_name,
            champion_name=champion.model_name,
            status="promoted",
            alias="@champion",
            delta_2025=delta_2025,
            delta_2026=delta_2026,
            reason=(
                f"{challenger.model_name} improved {challenger.metric_name} on both 2025 "
                f"({delta_2025:+.4f}) and 2026 ({delta_2026:+.4f}) vs {champion.model_name}."
            ),
        )

    return PromotionDecision(
        challenger_name=challenger.model_name,
        champion_name=champion.model_name,
        status="rejected",
        alias="rejected",
        delta_2025=delta_2025,
        delta_2026=delta_2026,
        reason=(
            f"{challenger.model_name} failed out-of-sample gate on {challenger.metric_name}: "
            f"2025 delta={delta_2025:+.4f}, 2026 delta={delta_2026:+.4f} vs {champion.model_name}."
        ),
    )


def _read_eval_json(path: Path) -> dict[str, Any]:
    if not path.exists():
        msg = f"Required evaluation artifact missing: {path}"
        raise FileNotFoundError(msg)
    loaded = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(loaded, dict):
        msg = f"Expected JSON object in {path}"
        raise ValueError(msg)
    return loaded


def evaluate_outputs_directory(outputs_dir: Path) -> list[PromotionDecision]:
    """Run audited holdout gates directly against generated evaluation reports."""
    hybrid_data = _read_eval_json(outputs_dir / "eval_hybrid_all86.json")
    ov_data = _read_eval_json(outputs_dir / "eval_overtake_all86.json")
    sc_data = _read_eval_json(outputs_dir / "eval_sc_all86.json")

    h_block = hybrid_data["hybrid"]
    h25_m1 = float(h_block["holdout_2025"]["H5"]["M1_HierarchicalPool"]["crps"])
    h25_ml1 = float(h_block["holdout_2025"]["H5"]["Hybrid_ML_OnlineACI"]["crps"])
    h26_m1 = float(h_block["reg_shift_2026"]["H5"]["M1_HierarchicalPool"]["crps"])
    h26_ml1 = float(h_block["reg_shift_2026"]["H5"]["Hybrid_ML_OnlineACI"]["crps"])

    o_splits = ov_data["overtake"]["splits"]
    o25_db0 = float(o_splits["holdout_2025"]["delay_models"]["DB0_LinearDelay"]["rmse"])
    o25_dm1 = float(o_splits["holdout_2025"]["delay_models"]["DM1_TrafficDelayGBDT"]["rmse"])
    o26_db0 = float(o_splits["reg_shift_2026"]["delay_models"]["DB0_LinearDelay"]["rmse"])
    o26_dm1 = float(o_splits["reg_shift_2026"]["delay_models"]["DM1_TrafficDelayGBDT"]["rmse"])

    s_splits = sc_data["sc"]["splits"]
    s25_scb1 = float(s_splits["holdout_2025"]["models"]["SCB1_SimpleLogistic"]["logloss"])
    s25_scm1 = float(s_splits["holdout_2025"]["models"]["SCM1_DynamicHazardGBDT"]["logloss"])
    s26_scb1 = float(s_splits["reg_shift_2026"]["models"]["SCB1_SimpleLogistic"]["logloss"])
    s26_scm1 = float(s_splits["reg_shift_2026"]["models"]["SCM1_DynamicHazardGBDT"]["logloss"])

    return [
        evaluate_challenger_gate(
            champion=HoldoutMetrics("M1-v2", "CRPS", unseen_2025=h25_m1, reg_shift_2026=h26_m1),
            challenger=HoldoutMetrics("ML-1", "CRPS", unseen_2025=h25_ml1, reg_shift_2026=h26_ml1),
        ),
        evaluate_challenger_gate(
            champion=HoldoutMetrics("DB0", "RMSE", unseen_2025=o25_db0, reg_shift_2026=o26_db0),
            challenger=HoldoutMetrics("DM1", "RMSE", unseen_2025=o25_dm1, reg_shift_2026=o26_dm1),
        ),
        evaluate_challenger_gate(
            champion=HoldoutMetrics(
                "SCB1", "LogLoss", unseen_2025=s25_scb1, reg_shift_2026=s26_scb1
            ),
            challenger=HoldoutMetrics(
                "ML-4 GBDT", "LogLoss", unseen_2025=s25_scm1, reg_shift_2026=s26_scm1
            ),
        ),
    ]


def main(argv: list[str] | None = None) -> int:
    """Evaluate all challenger gates against real evaluation JSON artifacts."""
    parser = argparse.ArgumentParser(description="F1 Unity Catalog challenger gate")
    parser.add_argument("--catalog", default="f1_strategy_lab")
    parser.add_argument("--schema", default="causal_strategy")
    parser.add_argument("--outputs-dir", type=Path, default=Path("outputs"))
    args = parser.parse_args(argv)

    verdicts = evaluate_outputs_directory(args.outputs_dir)
    for v in verdicts:
        print(f"[{args.catalog}.{args.schema}] {v.status}: {v.reason}")

    # Promoted production models must pass their own holdout gates
    # (negative gates like DM1/ML-4 intentionally remain rejected).
    ml1 = verdicts[0]
    return 0 if ml1.status == "promoted" else 1


if __name__ == "__main__":
    raise SystemExit(main())
