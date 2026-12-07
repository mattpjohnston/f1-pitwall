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
                recommendation_badge="NO_TELEMETRY",
                answer=f"No paired 20Hz car_data traces cached for {req.quali_slug}.",
                tool_receipts=[],
            )
        top_corners = sorted(tc.corners, key=lambda c: abs(c.corner_time_delta_s), reverse=True)[:3]
        biggest = top_corners[0] if top_corners else None
        corner_note = (
            f"Largest corner swing is Turn zone #{biggest.corner_index} "
            f"(s={biggest.s_norm:.2f}): {tc.driver_a_code} apex {biggest.apex_speed_a_kph:.0f} kph "
            f"vs {tc.driver_b_code} {biggest.apex_speed_b_kph:.0f} kph "
            f"(braking delta {biggest.braking_point_delta_m:+.1f} m, "
            f"dt {biggest.corner_time_delta_s:+.3f}s)."
            if biggest
            else "No heavy braking zone exceeded 45 kph delta."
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
            headline=(
                f"{tc.driver_a_code} vs {tc.driver_b_code} "
                f"({tc.lap_delta_s:+.3f}s) · {intel.circuit}"
            ),
            recommendation_badge=f"{tc.driver_a_code} +{sec_a}/{len(tc.mini_sectors)} SECTORS",
            answer=(
                f"{tc.driver_a_code} ({tc.driver_a_lap_s:.3f}s) beats {tc.driver_b_code} "
                f"({tc.driver_b_lap_s:.3f}s) by {abs(tc.lap_delta_s):.3f}s "
                f"across {tc.track_length_m:.0f}m. "
                f"Full throttle: {tc.full_throttle_pct_a:.1f}% vs {tc.full_throttle_pct_b:.1f}%; "
                f"top speed: {tc.top_speed_a_kph:.0f} vs {tc.top_speed_b_kph:.0f} kph. "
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
                f"Optimal Release +{rw.optimal_release_offset_s}s · "
                f"Clean Air {rw.optimal_clean_air_score:.0f}/100"
            ),
            recommendation_badge=f"RELEASE +{rw.optimal_release_offset_s}s",
            answer=(
                f"At {intel.circuit} ({intel.year} Q3), releasing at "
                f"+{rw.optimal_release_offset_s}s into the run window yields clean-air score "
                f"{rw.optimal_clean_air_score:.1f}/100 (net delta {rw.optimal_net_delta_s:+.3f}s) "
                f"across {len(rw.rival_bubbles)} active rivals. Track evolution is "
                f"{evo.slope_s_per_min:+.4f} s/min ({evo.total_session_gain_s:+.3f}s session; "
                f"Q3 holdout RMSE {evo.holdout_q3_rmse_s:.3f}s vs naive "
                f"{evo.naive_zero_evo_q3_rmse_s:.3f}s). Cutoffs: Q1 P15 {co.q1_cutoff_p15_s:.3f}s, "
                f"Q2 P10 {co.q2_cutoff_p10_s:.3f}s, Pole {co.pole_lap_s:.3f}s."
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
            headline=f"86-Race Gate: {len(passed)} Promoted · {len(rejected)} Honestly Rejected",
            recommendation_badge="HOLDOUT_GATED",
            answer=(
                f"Across {manifest['n_races_train']} train + {manifest['n_races_2025']} "
                f"unseen 2025 + {manifest['n_races_2026']} unseen 2026 races: Promoted ML "
                f"modules are {', '.join(passed)}. Rejected out-of-sample candidates where "
                f"classical DS baselines won cleanly are: {', '.join(rejected)}."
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
            tool_name="f1_core_sim.solve_nash_pit_duel_rust",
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
            f"Teammate Constructor-Points split peaks at {duel.ego_driver_code} "
            f"L{duel.cooperative_ego_lap} / {duel.rival_driver_code} "
            f"L{duel.cooperative_rival_lap} ({duel.cooperative_combined_points:.1f} pts)."
            if duel.same_team
            else f"Mixed Nash expected points: {duel.ego_driver_code} "
            f"{duel.nash_ego_expected_points:.2f} vs {duel.rival_driver_code} "
            f"{duel.nash_rival_expected_points:.2f}."
        )
        return CopilotResponse(
            intent="nash_duel",
            headline=(
                f"{duel.ego_driver_code} vs {duel.rival_driver_code} ({grid.circuit} L{d_lap}): "
                f"Stackelberg Box L{duel.stackelberg_ego_lap} ({compound})"
            ),
            recommendation_badge=f"BOX L{duel.stackelberg_ego_lap} · {compound}",
            answer=(
                f"Coupled 20-car strategy simulation ({req.n_rollouts} rollouts, {dt_ms:.1f} ms): "
                f"If {duel.ego_driver_code} commits to Box Lap {duel.stackelberg_ego_lap} "
                f"for {compound}, {duel.rival_driver_code}'s best response is Lap "
                f"{duel.stackelberg_rival_response_lap}, yielding "
                f"{duel.stackelberg_ego_points:.2f} expected pts for {duel.ego_driver_code} "
                f"with {duel.stackelberg_prob_ego_ahead * 100.0:.1f}% P(ahead). {coop_str}"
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
        tool_name="f1_core_sim.sweep_pit_rust",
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
        headline=f"{ego_car.driver_code} Optimal Pit Window: Lap {curve.best_pit_lap} ({compound})",
        recommendation_badge=f"BOX L{curve.best_pit_lap} · {curve.best_expected_points:.1f} PTS",
        answer=(
            f"20-car Monte Carlo sweep ({req.n_rollouts} rollouts, {dt_ms:.1f} ms) at "
            f"{grid.circuit} L{d_lap}: Best stop for {ego_car.driver_code} is Lap "
            f"{curve.best_pit_lap} onto {compound} (E[Pts]={curve.best_expected_points:.2f}, "
            f"E[Pos]=P{best_opt.expected_finish_pos:.2f}, "
            f"P(Podium)={best_opt.prob_podium * 100.0:.1f}%, "
            f"traffic delay {best_opt.expected_traffic_delay_s:.2f}s)."
        ),
        tool_receipts=[receipt],
    )
