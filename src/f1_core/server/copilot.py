"""Tool-Calling F1 Pit-Wall Strategy Engineer Copilot.

Every quantitative figure in a CopilotResponse is computed directly by invoking
f1-core tools (Rust Sim20 Monte Carlo, Rust Nash/Stackelberg pit duel solver,
Qualifying traffic/evolution engine, 20Hz telemetry comparator, or 86-race gate audit).
"""

from __future__ import annotations

import json
import re
import time
from pathlib import Path
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field

from f1_core.ingest.qualifying import load_qualifying_session
from f1_core.models.pit_policy import DryCompound
from f1_core.models.qualifying import build_qualifying_intelligence
from f1_core.sim.grid import SimInitialGrid
from f1_core.sim.rust_accel import solve_nash_pit_duel_rust, sweep_pit_window_rust

DRIVER_ALIASES: dict[str, str] = {
    "PIA": "PIA",
    "PIASTRI": "PIA",
    "NOR": "NOR",
    "NORRIS": "NOR",
    "RUS": "RUS",
    "RUSSELL": "RUS",
    "LEC": "LEC",
    "LECLERC": "LEC",
    "VER": "VER",
    "VERSTAPPEN": "VER",
    "HAM": "HAM",
    "HAMILTON": "HAM",
    "ANT": "ANT",
    "ANTONELLI": "ANT",
    "ALB": "ALB",
    "ALBON": "ALB",
    "SAI": "SAI",
    "SAINZ": "SAI",
    "ALO": "ALO",
    "ALONSO": "ALO",
    "GAS": "GAS",
    "GASLY": "GAS",
    "TSU": "TSU",
    "TSUNODA": "TSU",
    "HAD": "HAD",
    "HADJAR": "HAD",
    "HUL": "HUL",
    "HULKENBERG": "HUL",
    "OCO": "OCO",
    "OCON": "OCO",
    "BEA": "BEA",
    "BEARMAN": "BEA",
    "STR": "STR",
    "STROLL": "STR",
    "LAW": "LAW",
    "LAWSON": "LAW",
    "DOO": "DOO",
    "DOOHAN": "DOO",
    "BOR": "BOR",
    "BORTOLETO": "BOR",
}


class CopilotToolReceipt(BaseModel):
    """Exact record of one deterministic f1-core tool invocation."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    tool_name: str
    runtime_ms: float
    inputs: dict[str, str | int | float | bool | None]
    outputs: dict[str, str | int | float | bool | None]


class CopilotQueryRequest(BaseModel):
    """Incoming pit-wall engineer query bound to a race/qualifying context."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    prompt: str = Field(min_length=2, max_length=600)
    case_slug: str = Field(default="2025_sakhir")
    quali_slug: str = Field(default="2025_sakhir")
    n_rollouts: int = Field(default=200, ge=40, le=1000)


class CopilotResponse(BaseModel):
    """Grounded engineering brief backed by live tool receipts."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    intent: Literal[
        "nash_duel",
        "pit_window",
        "qualifying_traffic",
        "telemetry_corners",
        "model_gates",
    ]
    headline: str
    recommendation_badge: str
    answer: str
    tool_receipts: list[CopilotToolReceipt]


def _extract_driver_codes(prompt: str) -> list[str]:
    tokens = re.findall(r"[A-Za-z]{3,12}", prompt.upper())
    found: list[str] = []
    for tok in tokens:
        code = DRIVER_ALIASES.get(tok)
        if code is not None and code not in found:
            found.append(code)
    return found


def _extract_compound(prompt: str) -> DryCompound:
    up = prompt.upper()
    if "SOFT" in up:
        return "SOFT"
    if "MEDIUM" in up or "MED " in up:
        return "MEDIUM"
    return "HARD"


def _load_case_grid(bundles_dir: Path, slug: str) -> tuple[SimInitialGrid, str]:
    case_path = bundles_dir / f"case_{slug}.json"
    if not case_path.is_file():
        case_path = bundles_dir / "case_2025_sakhir.json"
    raw = json.loads(case_path.read_text(encoding="utf-8"))
    if not isinstance(raw, dict):
        raise ValueError(f"Expected JSON object in {case_path}")
    grid = SimInitialGrid.model_validate(raw["sim_grid"])
    default_code = str(raw.get("target_driver_code", ""))
    return grid, default_code


def run_pitwall_copilot(
    req: CopilotQueryRequest,
    *,
    bundles_dir: Path,
    quali_dir: Path,
) -> CopilotResponse:
    """Classify pit-wall question, execute real f1-core Rust/Python tools, and format brief."""
    low = req.prompt.lower()
    codes = _extract_driver_codes(req.prompt)
    compound = _extract_compound(req.prompt)

    # 1. Telemetry braking / apex / mini-sector intent
    if any(
        k in low for k in ("brak", "apex", "telemetry", "throttle", "speed", "corner", "sector")
    ):
        t0 = time.perf_counter()
        sess = load_qualifying_session(req.quali_slug, quali_dir=quali_dir)
        intel = build_qualifying_intelligence(sess)
        dt_ms = (time.perf_counter() - t0) * 1000.0
        tc = intel.telemetry_comparison
        if tc is None:
            return CopilotResponse(
                intent="telemetry_corners",
                headline="Telemetry unavailable for selected qualifying session",
                recommendation_badge="NO TELEMETRY",
                answer=f"No paired 20Hz telemetry traces are available for {req.quali_slug}.",
                tool_receipts=[],
            )
        top_corners = sorted(tc.corners, key=lambda c: abs(c.corner_time_delta_s), reverse=True)[:3]
        biggest = top_corners[0] if top_corners else None
        corner_note = (
            f"The largest corner swing is at Corner {biggest.corner_index}, at "
            f"{biggest.s_norm * 100:.0f}% lap distance. {tc.driver_a_code} carries "
            f"{biggest.apex_speed_a_kph:.0f} kph at the apex against "
            f"{biggest.apex_speed_b_kph:.0f} kph for {tc.driver_b_code}, with a "
            f"{biggest.braking_point_delta_m:+.1f} m braking delta and "
            f"{biggest.corner_time_delta_s:+.3f}s time delta."
            if biggest
            else "No heavy braking zone exceeded a 45 kph speed drop."
        )
        sec_a = sum(1 for ms in tc.mini_sectors if ms.winner == "A")
        sec_b = sum(1 for ms in tc.mini_sectors if ms.winner == "B")
        receipt = CopilotToolReceipt(
            tool_name="compare_driver_telemetry_20hz",
            runtime_ms=round(dt_ms, 2),
            inputs={"quali_slug": req.quali_slug, "n_samples": len(tc.samples)},
            outputs={
                "driver_a": tc.driver_a_code,
                "driver_b": tc.driver_b_code,
                "lap_delta_s": tc.lap_delta_s,
                "top_speed_a_kph": tc.top_speed_a_kph,
                "top_speed_b_kph": tc.top_speed_b_kph,
                "mini_sectors_a": sec_a,
                "mini_sectors_b": sec_b,
            },
        )
        return CopilotResponse(
            intent="telemetry_corners",
            headline=f"{tc.driver_a_code} vs {tc.driver_b_code} at {intel.circuit}",
            recommendation_badge=f"{tc.driver_a_code} {sec_a}/{len(tc.mini_sectors)} SECTORS",
            answer=(
                f"{tc.driver_a_code} sets {tc.driver_a_lap_s:.3f}s, beating "
                f"{tc.driver_b_code} at {tc.driver_b_lap_s:.3f}s by {abs(tc.lap_delta_s):.3f}s "
                f"over {tc.track_length_m:.0f} m. Full-throttle share is "
                f"{tc.full_throttle_pct_a:.1f}% versus {tc.full_throttle_pct_b:.1f}%, and top "
                f"speed is {tc.top_speed_a_kph:.0f} versus {tc.top_speed_b_kph:.0f} kph. "
                f"{corner_note}"
            ),
            tool_receipts=[receipt],
        )

    # 2. Qualifying release window / traffic / track evolution / cutoff intent
    if any(
        k in low for k in ("quali", "q1", "q2", "q3", "release", "clean air", "cutoff", "evolution")
    ):
        t0 = time.perf_counter()
        sess = load_qualifying_session(req.quali_slug, quali_dir=quali_dir)
        intel = build_qualifying_intelligence(sess)
        dt_ms = (time.perf_counter() - t0) * 1000.0
        rw = intel.release_window
        evo = intel.track_evolution
        co = intel.cutoffs
        receipt = CopilotToolReceipt(
            tool_name="qualifying_release_and_evolution_engine",
            runtime_ms=round(dt_ms, 2),
            inputs={"quali_slug": req.quali_slug, "active_rivals": len(rw.rival_bubbles)},
            outputs={
                "optimal_release_offset_s": rw.optimal_release_offset_s,
                "clean_air_score": rw.optimal_clean_air_score,
                "evo_s_per_min": evo.slope_s_per_min,
                "q3_holdout_rmse_s": evo.holdout_q3_rmse_s,
                "q2_cutoff_p10_s": co.q2_cutoff_p10_s,
            },
        )
        return CopilotResponse(
            intent="qualifying_traffic",
            headline=(
                f"Optimal release +{rw.optimal_release_offset_s}s · "
                f"Clean air {rw.optimal_clean_air_score:.0f}/100"
            ),
            recommendation_badge=f"RELEASE +{rw.optimal_release_offset_s}s",
            answer=(
                f"In {intel.year} Q3 at {intel.circuit}, releasing at "
                f"+{rw.optimal_release_offset_s}s scores {rw.optimal_clean_air_score:.1f}/100 for "
                f"clean air against {len(rw.rival_bubbles)} rivals on track, for a net gain of "
                f"{rw.optimal_net_delta_s:+.3f}s. Track evolution is "
                f"{evo.slope_s_per_min:+.4f} s/min, or {evo.total_session_gain_s:+.3f}s over the "
                f"session, with Q3 holdout RMSE of {evo.holdout_q3_rmse_s:.3f}s versus "
                f"{evo.naive_zero_evo_q3_rmse_s:.3f}s for the zero-evolution baseline. Session "
                f"cut-offs are Q1 P15 at {co.q1_cutoff_p15_s:.3f}s, Q2 P10 at "
                f"{co.q2_cutoff_p10_s:.3f}s, and pole at {co.pole_lap_s:.3f}s."
            ),
            tool_receipts=[receipt],
        )

    # 3. Model gate / ablation / rejected ML audit intent
    if any(
        k in low for k in ("gate", "reject", "ablation", "cqr", "mlp", "cliff", "crps", "brier")
    ):
        t0 = time.perf_counter()
        manifest = json.loads((bundles_dir / "benchmark_manifest.json").read_text(encoding="utf-8"))
        models = manifest.get("models", [])
        passed = [m["model_id"] for m in models if m.get("verdict") == "PASSED"]
        rejected = [m["model_id"] for m in models if m.get("verdict") == "NEGATIVE_REJECTED"]
        dt_ms = (time.perf_counter() - t0) * 1000.0
        receipt = CopilotToolReceipt(
            tool_name="audit_86_race_promotion_gate",
            runtime_ms=round(dt_ms, 2),
            inputs={
                "n_races_2025": manifest["n_races_2025"],
                "n_races_2026": manifest["n_races_2026"],
            },
            outputs={"n_promoted": len(passed), "n_rejected": len(rejected)},
        )
        return CopilotResponse(
            intent="model_gates",
            headline=f"86-race holdout gates: {len(passed)} promoted, {len(rejected)} rejected",
            recommendation_badge="HOLDOUT AUDIT",
            answer=(
                f"Each model trained on {manifest['n_races_train']} races from 2023 and 2024, "
                f"then scored on {manifest['n_races_2025']} unseen 2025 races and "
                f"{manifest['n_races_2026']} unseen 2026 races. Promoted models: "
                f"{', '.join(passed)}. Rejected models where statistical baselines won: "
                f"{', '.join(rejected)}."
            ),
            tool_receipts=[receipt],
        )

    # 4. Nash / Stackelberg 2-car undercut/cover duel or teammate split intent
    grid, default_code = _load_case_grid(bundles_dir, req.case_slug)
    car_by_code = {c.driver_code.upper(): c for c in grid.cars}
    sorted_cars = sorted(grid.cars, key=lambda c: c.cum_time_s)

    is_duel = len(codes) >= 2 or any(
        k in low for k in ("nash", "undercut", "cover", "duel", "rival", "teammate", "split", "vs")
    )
    if is_duel:
        ego_car = car_by_code.get(codes[0], sorted_cars[0]) if codes else sorted_cars[0]
        if len(codes) >= 2 and codes[1] in car_by_code and codes[1] != ego_car.driver_code:
            riv_car = car_by_code[codes[1]]
        else:
            riv_car = next(
                (c for c in sorted_cars if c.driver_number != ego_car.driver_number),
                sorted_cars[1],
            )
        d_lap = grid.decision_lap
        cands: list[int | None] = [
            lap for lap in (d_lap + 1, d_lap + 2, d_lap + 4, d_lap + 6) if lap < grid.total_laps - 1
        ]
        t0 = time.perf_counter()
        duel = solve_nash_pit_duel_rust(
            grid,
            ego_car.driver_number,
            riv_car.driver_number,
            cands,
            next_compound=compound,
            n_rollouts=req.n_rollouts,
            seed=42,
        )
        dt_ms = (time.perf_counter() - t0) * 1000.0
        receipt = CopilotToolReceipt(
            tool_name="solve_nash_pit_duel",
            runtime_ms=round(dt_ms, 2),
            inputs={
                "circuit": grid.circuit,
                "decision_lap": d_lap,
                "ego": ego_car.driver_code,
                "rival": riv_car.driver_code,
                "compound": compound,
                "n_rollouts": req.n_rollouts,
            },
            outputs={
                "stackelberg_ego_lap": duel.stackelberg_ego_lap,
                "stackelberg_rival_lap": duel.stackelberg_rival_response_lap,
                "stackelberg_ego_pts": round(duel.stackelberg_ego_points, 2),
                "prob_ego_ahead": round(duel.stackelberg_prob_ego_ahead, 3),
                "coop_combined_pts": round(duel.cooperative_combined_points, 2),
            },
        )
        coop_str = (
            f"Teammate constructor points peak at {duel.ego_driver_code} on Lap "
            f"{duel.cooperative_ego_lap} and {duel.rival_driver_code} on Lap "
            f"{duel.cooperative_rival_lap} for {duel.cooperative_combined_points:.1f} points."
            if duel.same_team
            else f"Mixed-strategy Nash expected points are {duel.nash_ego_expected_points:.2f} "
            f"for {duel.ego_driver_code} versus {duel.nash_rival_expected_points:.2f} for "
            f"{duel.rival_driver_code}."
        )
        return CopilotResponse(
            intent="nash_duel",
            headline=(
                f"{duel.ego_driver_code} vs {duel.rival_driver_code} at {grid.circuit}, "
                f"Lap {d_lap}: pit Lap {duel.stackelberg_ego_lap} for {compound}"
            ),
            recommendation_badge=f"BOX LAP {duel.stackelberg_ego_lap} · {compound}",
            answer=(
                f"Across {req.n_rollouts} coupled 20-car simulations in {dt_ms:.1f} ms, if "
                f"{duel.ego_driver_code} pits on Lap {duel.stackelberg_ego_lap} for {compound}, "
                f"{duel.rival_driver_code}'s best response is Lap "
                f"{duel.stackelberg_rival_response_lap}. That gives {duel.ego_driver_code} "
                f"{duel.stackelberg_ego_points:.2f} expected points and a "
                f"{duel.stackelberg_prob_ego_ahead * 100.0:.1f}% chance of finishing ahead. "
                f"{coop_str}"
            ),
            tool_receipts=[receipt],
        )

    # 5. Default: Single-car 20-car CRN pit window counterfactual sweep
    fallback_code = default_code or sorted_cars[0].driver_code
    ego_car = (
        car_by_code.get(codes[0], car_by_code.get(fallback_code, sorted_cars[0]))
        if codes
        else car_by_code.get(fallback_code, sorted_cars[0])
    )
    d_lap = grid.decision_lap
    cands_opt: list[int | None] = list(range(d_lap + 1, min(grid.total_laps - 2, d_lap + 11), 2))
    t0 = time.perf_counter()
    curve = sweep_pit_window_rust(
        grid,
        ego_car.driver_number,
        cands_opt,
        next_compound=compound,
        n_rollouts=req.n_rollouts,
        seed=42,
        include_sensitivity=True,
    )
    dt_ms = (time.perf_counter() - t0) * 1000.0
    best_opt = max(curve.options, key=lambda o: o.expected_points)
    receipt = CopilotToolReceipt(
        tool_name="sweep_pit_window",
        runtime_ms=round(dt_ms, 2),
        inputs={
            "circuit": grid.circuit,
            "decision_lap": d_lap,
            "driver": ego_car.driver_code,
            "compound": compound,
            "n_rollouts": req.n_rollouts,
        },
        outputs={
            "best_pit_lap": curve.best_pit_lap,
            "best_expected_points": round(curve.best_expected_points, 2),
            "expected_finish_pos": round(best_opt.expected_finish_pos, 2),
            "prob_podium": round(best_opt.prob_podium, 3),
        },
    )
    return CopilotResponse(
        intent="pit_window",
        headline=(
            f"{ego_car.driver_code} optimal pit window: Lap {curve.best_pit_lap} on {compound}"
        ),
        recommendation_badge=f"BOX LAP {curve.best_pit_lap} · {curve.best_expected_points:.1f} PTS",
        answer=(
            f"Across {req.n_rollouts} 20-car simulations from Lap {d_lap} at {grid.circuit} in "
            f"{dt_ms:.1f} ms, the best stop for {ego_car.driver_code} is Lap {curve.best_pit_lap} "
            f"onto {compound}. Expected finish is P{best_opt.expected_finish_pos:.2f} with "
            f"{curve.best_expected_points:.2f} expected points, a "
            f"{best_opt.prob_podium * 100.0:.1f}% podium chance, and "
            f"{best_opt.expected_traffic_delay_s:.2f}s of expected rejoin traffic delay."
        ),
        tool_receipts=[receipt],
    )
