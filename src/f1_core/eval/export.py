"""Derived static JSON replay-bundle exporter for audited unseen-race case studies.

Produces compact, versioned, Pydantic-validated JSON artifacts containing strictly
derived model posteriors, scored ex-ante forecasts vs actuals, and explicitly tagged
simulated counterfactual regret curves (zero raw OpenF1/FOM payloads).
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Literal

import numpy as np
from pydantic import BaseModel, ConfigDict, Field

from f1_core.core.events import LapEvent, PitEvent, RaceControlEvent
from f1_core.core.snapshot import TrackStatus
from f1_core.core.types import RaceData
from f1_core.engine import StrategyEngine
from f1_core.ingest.loader import build_event_stream
from f1_core.models.overtake import OvertakeModelBundle
from f1_core.models.pace_bayes import PriorParams
from f1_core.models.pace_hybrid import (
    CausalFeatureStream,
    HybridPaceBundle,
    OnlineACI,
    compute_hybrid_scale,
)
from f1_core.models.pit_policy import (
    DryCompound,
    PitPolicyBundle,
    build_pit_hazard_dataset,
)
from f1_core.models.sc_hazard import (
    SCHazardModelBundle,
    extract_sc_hazard_observations,
)
from f1_core.sim.sim20 import (
    JointStrategyOption,
    PitWindowRegretCurve,
    SimInitialGrid,
    SimModelBundle,
    build_sim_grid_at_lap,
    sweep_joint_strategy_grid,
    sweep_pit_window_regret,
)

BUNDLE_SCHEMA_VERSION = "1.0.0"


@dataclass(frozen=True)
class CaseStudySpec:
    slug: str
    title: str
    subtitle: str
    narrative_tag: str
    session_key: int
    target_driver_number: int
    decision_lap: int
    actual_pit_lap: int
    next_compound: DryCompound
    candidate_pit_laps: tuple[int, ...]


DEFAULT_CASE_STUDIES: tuple[CaseStudySpec, ...] = (
    CaseStudySpec(
        slug="2025_sakhir",
        title="2025 Bahrain GP (Sakhir)",
        subtitle="Dry Undercut Battle, Causal 5s Penalty Detection & Piastri Pit-Window Regret",
        narrative_tag="UNDERCUT_AND_PENALTY",
        session_key=10014,
        target_driver_number=81,
        decision_lap=11,
        actual_pit_lap=14,
        next_compound="MEDIUM",
        candidate_pit_laps=(12, 13, 14, 15, 16, 17),
    ),
    CaseStudySpec(
        slug="2025_silverstone",
        title="2025 British GP (Silverstone)",
        subtitle="Mixed-Weather Crossover, Wet-Regime ACI Adaptation & Slick Pit Timing",
        narrative_tag="WET_CROSSOVER_ACI",
        session_key=9947,
        target_driver_number=4,
        decision_lap=39,
        actual_pit_lap=44,
        next_compound="MEDIUM",
        candidate_pit_laps=(40, 41, 42, 43, 44, 45, 46),
    ),
    CaseStudySpec(
        slug="2026_madring",
        title="2026 Madrid GP (Madring)",
        subtitle="Brand-New Unseen Circuit & 2026 Regulation-Shift Online Adaptation",
        narrative_tag="REG_SHIFT_UNSEEN_CIRCUIT",
        session_key=11369,
        target_driver_number=12,
        decision_lap=11,
        actual_pit_lap=14,
        next_compound="HARD",
        candidate_pit_laps=(12, 13, 14, 15, 16, 17, 18),
    ),
    CaseStudySpec(
        slug="2026_mexico_city",
        title="2026 Mexico City GP (Autodromo Hermanos Rodriguez)",
        subtitle="High-Altitude Red Bull vs Ferrari Strategy, Late Safety Cars & 0.77s Finish",
        narrative_tag="SAFETY_CAR_THRILLER",
        session_key=11404,
        target_driver_number=3,
        decision_lap=24,
        actual_pit_lap=27,
        next_compound="SOFT",
        candidate_pit_laps=(25, 26, 27, 28, 29, 30),
    ),
)


class LapTimelineCarFrame(BaseModel):
    """Derived per-car state at a leader lap for the causal lap scrubber."""

    model_config = ConfigDict(frozen=True, extra="forbid", allow_inf_nan=False)

    driver_number: int = Field(ge=1, le=99)
    driver_code: str = Field(min_length=1, max_length=8)
    team_name: str = Field(min_length=1)
    live_position: int = Field(ge=1, le=25)
    pit_corrected_position: int = Field(ge=1, le=25)
    stops_completed: int = Field(ge=0)
    compound: str = Field(min_length=1)
    tyre_age: int = Field(ge=0)
    gap_to_leader_s: float = Field(ge=0.0, allow_inf_nan=False)
    unserved_penalty_s: float = Field(ge=0.0, allow_inf_nan=False)
    has_unserved_drive_through: bool = False
    deg_slope_mean: float | None = Field(default=None, allow_inf_nan=False)
    pred_lap_h1_s: float | None = Field(default=None, gt=0.0, allow_inf_nan=False)
    pred_lap_h5_s: float | None = Field(default=None, gt=0.0, allow_inf_nan=False)
    pred_lap_h5_hw80_s: float | None = Field(default=None, ge=0.0, allow_inf_nan=False)
    pit_next_lap_prob: float | None = Field(default=None, ge=0.0, le=1.0, allow_inf_nan=False)


class LapTimelineFrame(BaseModel):
    """Derived full-field state emitted at each leader lap crossing."""

    model_config = ConfigDict(frozen=True, extra="forbid", allow_inf_nan=False)

    lap_number: int = Field(ge=1)
    track_status: TrackStatus
    track_temp: float = Field(ge=-20.0, le=90.0, allow_inf_nan=False)
    rainfall: int = Field(ge=0, le=1)
    sc_hazard_next5: float | None = Field(default=None, ge=0.0, le=1.0, allow_inf_nan=False)
    cars: list[LapTimelineCarFrame]


class ScoredExAnteLapPoint(BaseModel):
    """Strictly ex-ante H=+5 pace prediction issued at issue_lap scored against target_lap."""

    model_config = ConfigDict(frozen=True, extra="forbid", allow_inf_nan=False)

    issue_lap: int = Field(ge=1)
    target_lap: int = Field(ge=2)
    compound: str = Field(min_length=1)
    actual_lap_s: float = Field(gt=0.0, allow_inf_nan=False)
    m1_pred_s: float = Field(gt=0.0, allow_inf_nan=False)
    hybrid_pred_s: float = Field(gt=0.0, allow_inf_nan=False)
    aci_lo80_s: float = Field(allow_inf_nan=False)
    aci_hi80_s: float = Field(allow_inf_nan=False)
    inside_80: bool


class KeyRaceEvent(BaseModel):
    """Derived timeline callout (penalty, SC/VSC deployment, or pit stop)."""

    model_config = ConfigDict(frozen=True, extra="forbid", allow_inf_nan=False)

    lap_number: int = Field(ge=1)
    kind: Literal["PENALTY", "SAFETY_CAR", "PIT_STOP"]
    label: str = Field(min_length=1)


class CaseStudyAuditBundle(BaseModel):
    """Self-contained derived audit bundle consumed by the static Replay Inspector UI."""

    model_config = ConfigDict(frozen=True, extra="forbid", allow_inf_nan=False)

    schema_version: str = Field(default=BUNDLE_SCHEMA_VERSION, min_length=1)
    slug: str = Field(min_length=1)
    title: str = Field(min_length=1)
    subtitle: str = Field(min_length=1)
    narrative_tag: str = Field(min_length=1)
    session_key: int = Field(ge=1)
    year: int = Field(ge=2018, le=2035)
    circuit: str = Field(min_length=1)
    total_laps: int = Field(ge=1)
    has_rain: bool
    target_driver_number: int = Field(ge=1, le=99)
    target_driver_code: str = Field(min_length=1, max_length=8)
    target_team_name: str = Field(min_length=1)
    decision_lap: int = Field(ge=1)
    actual_pit_lap: int = Field(ge=1)
    actual_finish_position: int = Field(ge=1, le=25)
    scored_section_tag: Literal["SCORED_EX_ANTE_VS_ACTUAL"] = "SCORED_EX_ANTE_VS_ACTUAL"
    scored_target_h5: list[ScoredExAnteLapPoint]
    scored_h5_summary: dict[str, float]
    simulated_section_tag: Literal["SIMULATED_COUNTERFACTUAL_NOT_OBSERVED"] = (
        "SIMULATED_COUNTERFACTUAL_NOT_OBSERVED"
    )
    regret_curve: PitWindowRegretCurve
    joint_strategy_options: list[JointStrategyOption] = Field(default_factory=list)
    sim_grid: SimInitialGrid | None = None
    lap_timeline: list[LapTimelineFrame]
    key_events: list[KeyRaceEvent]


class BenchmarkCardMetric(BaseModel):
    """Compact summary row for the portfolio benchmark overview."""

    model_config = ConfigDict(frozen=True, extra="forbid", allow_inf_nan=False)

    model_id: str = Field(min_length=1)
    task: str = Field(min_length=1)
    split_2025: str = Field(min_length=1)
    split_2026: str = Field(min_length=1)
    verdict: Literal["PASSED", "CONDITIONAL", "NEGATIVE_REJECTED"]


class CaseStudyIndexEntry(BaseModel):
    """Index item pointing the static inspector to one derived case-study JSON file."""

    model_config = ConfigDict(frozen=True, extra="forbid", allow_inf_nan=False)

    slug: str = Field(min_length=1)
    title: str = Field(min_length=1)
    subtitle: str = Field(min_length=1)
    narrative_tag: str = Field(min_length=1)
    filename: str = Field(min_length=1)
    year: int = Field(ge=2018, le=2035)
    circuit: str = Field(min_length=1)
    target_driver_code: str = Field(min_length=1, max_length=8)


class BenchmarkManifestBundle(BaseModel):
    """Top-level manifest linking aggregate 86-race benchmark proofs and case-study bundles."""

    model_config = ConfigDict(frozen=True, extra="forbid", allow_inf_nan=False)

    schema_version: str = Field(default=BUNDLE_SCHEMA_VERSION, min_length=1)
    n_races_train: int = Field(ge=1)
    n_races_2025: int = Field(ge=1)
    n_races_2026: int = Field(ge=1)
    sim20_1000_rollouts_median_ms: float = Field(gt=0.0, allow_inf_nan=False)
    models: list[BenchmarkCardMetric]
    case_studies: list[CaseStudyIndexEntry]


def _build_scored_h5_series(
    race: RaceData,
    priors: PriorParams,
    pace_bundle: HybridPaceBundle | None,
    target_driver: int,
) -> tuple[list[ScoredExAnteLapPoint], dict[str, float]]:
    """Compute strictly ex-ante H=+5 predictions vs actual clean laps for target_driver."""
    stream = CausalFeatureStream(priors, pooling_mode="team_adaptive")
    stream.reset(race.circuit, race.total_laps)
    by_dl = {(lp.driver_number, lp.lap_number): lp for lp in race.laps}
    aci80 = OnlineACI(alpha=0.20, step_size=0.04, horizon=5)

    points: list[ScoredExAnteLapPoint] = []
    for lp in race.laps:
        aci80.resolve_if_present(lp)
        stream.observe(lp)
        if not lp.is_clean:
            continue
        built = stream.build_features(lp, 5)
        if built is None:
            continue
        vec, m1_mean, m1_std = built
        resid = (
            float(pace_bundle.models[5].predict(vec.reshape(1, -1))[0])
            if pace_bundle is not None and 5 in pace_bundle.models
            else 0.0
        )
        hyb_mean = m1_mean + resid
        hyb_scale = compute_hybrid_scale(m1_std, pace_bundle, 5)
        lo_hw80, hi_hw80 = aci80.register_bounds(
            lp.driver_number,
            lp.lap_number + 5,
            hyb_mean,
            hyb_scale,
            stint_number=lp.stint_number,
        )

        if lp.driver_number != target_driver:
            continue
        fut = by_dl.get((lp.driver_number, lp.lap_number + 5))
        if fut is None or not fut.is_clean or fut.stint_number != lp.stint_number:
            continue
        has_mid_neut = any(
            (mid := by_dl.get((lp.driver_number, lp.lap_number + k))) is not None
            and mid.is_neutralized
            for k in range(1, 6)
        )
        if has_mid_neut:
            continue
        lo80 = hyb_mean - lo_hw80
        hi80 = hyb_mean + hi_hw80
        points.append(
            ScoredExAnteLapPoint(
                issue_lap=lp.lap_number,
                target_lap=fut.lap_number,
                compound=lp.compound,
                actual_lap_s=round(fut.lap_duration, 3),
                m1_pred_s=round(m1_mean, 3),
                hybrid_pred_s=round(hyb_mean, 3),
                aci_lo80_s=round(lo80, 3),
                aci_hi80_s=round(hi80, 3),
                inside_80=(lo80 <= fut.lap_duration <= hi80),
            )
        )

    if not points:
        return [], {"n_laps": 0.0, "mae_m1_s": 0.0, "mae_hybrid_s": 0.0, "aci_cov80": 0.0}
    mae_m1 = float(np.mean([abs(p.actual_lap_s - p.m1_pred_s) for p in points]))
    mae_hyb = float(np.mean([abs(p.actual_lap_s - p.hybrid_pred_s) for p in points]))
    cov80 = float(np.mean([1.0 if p.inside_80 else 0.0 for p in points]))
    return points, {
        "n_laps": float(len(points)),
        "mae_m1_s": round(mae_m1, 3),
        "mae_hybrid_s": round(mae_hyb, 3),
        "aci_cov80": round(cov80, 3),
    }


def export_case_study_bundle(
    race: RaceData,
    spec: CaseStudySpec,
    priors: PriorParams,
    *,
    pace_bundle: HybridPaceBundle | None = None,
    pit_bundle: PitPolicyBundle | None = None,
    overtake_bundle: OvertakeModelBundle | None = None,
    sc_bundle: SCHazardModelBundle | None = None,
    data_dir: Path | None = None,
    n_rollouts: int = 600,
    seed: int = 42,
) -> CaseStudyAuditBundle:
    """Build a complete, strictly causal derived audit bundle for one unseen race."""
    # 1. Precompute causal per-(driver_code, lap) pit probabilities from calibrated PM2.
    pit_prob_map: dict[tuple[str, int], float] = {}
    if pit_bundle is not None:
        pit_rows = build_pit_hazard_dataset([race], priors)
        if pit_rows:
            x_full = np.vstack([r.full_x for r in pit_rows])
            probs = pit_bundle.predict_pit_proba_full(x_full)
            for row, p in zip(pit_rows, probs, strict=True):
                pit_prob_map[(row.driver_code, row.lap_number)] = round(float(p), 4)

    # 2. Precompute causal per-lap SC/VSC hazard from regularized SCB1.
    sc_prob_by_lap: dict[int, float] = {}
    if sc_bundle is not None:
        sc_obs = extract_sc_hazard_observations(
            [race],
            data_dir,
            sc_bundle.circuit_sc_rates,
            sc_bundle.global_sc_rate,
            horizon=sc_bundle.horizon,
        )
        for obs in sc_obs:
            pred = sc_bundle.predict(obs.features, model="logistic")
            sc_prob_by_lap[obs.lap_number] = round(pred.prob_sc_vsc_next_h, 4)

    # 3. Replay unified chronological event stream through StrategyEngine for lap scrubber.
    stream = build_event_stream(race, data_dir)
    engine = StrategyEngine(priors=priors, hybrid_bundle=pace_bundle)
    engine.reset(race.spec.session_key, race.spec.year, race.circuit, race.total_laps)

    timeline: list[LapTimelineFrame] = []
    key_events: list[KeyRaceEvent] = []
    seen_sc_laps: set[tuple[int, str]] = set()
    current_lap = 0
    seen_penalties = 0

    def _record_lap_frame() -> None:
        snap = engine.snapshot()
        if snap.leader_lap <= 0:
            return
        car_frames = [
            LapTimelineCarFrame(
                driver_number=c.driver_number,
                driver_code=c.driver_code,
                team_name=c.team_name,
                live_position=c.live_position,
                pit_corrected_position=c.pit_corrected_position,
                stops_completed=c.stops_completed,
                compound=c.compound,
                tyre_age=c.tyre_age,
                gap_to_leader_s=round(c.gap_to_leader_s, 2),
                unserved_penalty_s=round(c.unserved_penalty_s, 1),
                has_unserved_drive_through=engine.penalties.has_unserved_drive_through(
                    c.driver_number
                ),
                deg_slope_mean=(
                    round(c.deg_slope_mean, 4) if c.deg_slope_mean is not None else None
                ),
                pred_lap_h1_s=(round(c.pred_lap_h1_s, 3) if c.pred_lap_h1_s is not None else None),
                pred_lap_h5_s=(round(c.pred_lap_h5_s, 3) if c.pred_lap_h5_s is not None else None),
                pred_lap_h5_hw80_s=(
                    round(c.pred_lap_h5_hw80_s, 3) if c.pred_lap_h5_hw80_s is not None else None
                ),
                pit_next_lap_prob=pit_prob_map.get((c.driver_code, c.lap_number)),
            )
            for c in snap.cars
        ]
        timeline.append(
            LapTimelineFrame(
                lap_number=snap.leader_lap,
                track_status=snap.track_status,
                track_temp=round(snap.track_temp, 1),
                rainfall=snap.rainfall,
                sc_hazard_next5=sc_prob_by_lap.get(snap.leader_lap),
                cars=car_frames,
            )
        )

    for ev in stream:
        # Snapshot lap L right before lap L+1 starts finishing so all lead-lap cars
        # have completed lap L and live gaps to leader reflect exact lap-end intervals.
        if isinstance(ev, LapEvent) and ev.lap.lap_number > current_lap:
            if current_lap > 0:
                _record_lap_frame()
            current_lap = ev.lap.lap_number
        engine.observe(ev)
        if isinstance(ev, RaceControlEvent):
            msg_u = ev.message.upper()
            lap_hint = ev.lap_number if ev.lap_number is not None and ev.lap_number >= 1 else None
            if lap_hint is not None:
                if "SAFETY CAR DEPLOYED" in msg_u and "VIRTUAL" not in msg_u:
                    if (lap_hint, "SC") not in seen_sc_laps:
                        seen_sc_laps.add((lap_hint, "SC"))
                        key_events.append(
                            KeyRaceEvent(
                                lap_number=lap_hint, kind="SAFETY_CAR", label="Safety Car deployed"
                            )
                        )
                elif (
                    "VIRTUAL SAFETY CAR DEPLOYED" in msg_u and (lap_hint, "VSC") not in seen_sc_laps
                ):
                    seen_sc_laps.add((lap_hint, "VSC"))
                    key_events.append(
                        KeyRaceEvent(lap_number=lap_hint, kind="SAFETY_CAR", label="VSC deployed")
                    )
            all_pens = engine.penalties.all_issued_penalties
            if len(all_pens) > seen_penalties:
                for p in all_pens[seen_penalties:]:
                    p_lap = max(1, p.issued_lap if p.issued_lap is not None else current_lap)
                    pen_lbl = (
                        f"Car #{p.driver_number} drive-through penalty"
                        if p.kind == "DRIVE_THROUGH"
                        else f"Car #{p.driver_number} +{int(p.seconds)}s {p.kind.lower()} penalty"
                    )
                    key_events.append(KeyRaceEvent(lap_number=p_lap, kind="PENALTY", label=pen_lbl))
                seen_penalties = len(all_pens)
        elif isinstance(ev, PitEvent) and ev.pit.driver_number == spec.target_driver_number:
            key_events.append(
                KeyRaceEvent(
                    lap_number=max(1, ev.pit.lap_number),
                    kind="PIT_STOP",
                    label=(
                        f"{ev.pit.driver_code} pits L{ev.pit.lap_number}: "
                        f"{ev.pit.compound_before} -> {ev.pit.compound_after}"
                    ),
                )
            )

    if current_lap > 0:
        _record_lap_frame()

    final_snap = engine.snapshot()
    target_car_final = next(
        (c for c in final_snap.cars if c.driver_number == spec.target_driver_number),
        final_snap.cars[0],
    )

    # 4. Scored ex-ante H=+5 series vs actuals for target driver.
    scored_pts, scored_summary = _build_scored_h5_series(
        race, priors, pace_bundle, spec.target_driver_number
    )

    # 5. Simulated counterfactual 20-car pit-window regret curve + sensitivity decomposition.
    ov_rate = (
        overtake_bundle.circuit_pass_rates.get(race.circuit, overtake_bundle.global_pass_rate)
        if overtake_bundle is not None
        else 0.08
    )
    sc_rate = (
        sc_bundle.circuit_sc_rates.get(race.circuit, sc_bundle.global_sc_rate)
        if sc_bundle is not None
        else 0.03
    )
    grid = build_sim_grid_at_lap(
        race,
        priors,
        decision_lap=spec.decision_lap,
        target_driver=spec.target_driver_number,
        data_dir=data_dir,
        circuit_overtake_rate=ov_rate,
        circuit_sc_rate=sc_rate,
        use_practice_priors=True,
    )
    sim_models = SimModelBundle(
        pit_policy=pit_bundle,
        overtake=overtake_bundle,
        sc_hazard=sc_bundle,
    )
    regret_curve = sweep_pit_window_regret(
        grid,
        driver_number=spec.target_driver_number,
        candidate_pit_laps=list(spec.candidate_pit_laps),
        next_compound=spec.next_compound,
        actual_pit_lap=spec.actual_pit_lap,
        models=sim_models,
        n_rollouts=n_rollouts,
        seed=seed,
        include_sensitivity=True,
    )

    joint_options: list[JointStrategyOption] = []
    if not race.has_rain and (race.total_laps - spec.decision_lap) >= 22:
        s1_cands = [
            spec.decision_lap + 2,
            spec.actual_pit_lap,
            min(spec.actual_pit_lap + 3, race.total_laps - 14),
        ]
        mid_lap = min(
            max(spec.actual_pit_lap + 16, (spec.actual_pit_lap + race.total_laps) // 2),
            race.total_laps - 8,
        )
        s2_cands = [mid_lap, min(mid_lap + 4, race.total_laps - 6)]
        joint_options = sweep_joint_strategy_grid(
            grid,
            driver_number=spec.target_driver_number,
            stop1_laps=sorted(set(s1_cands)),
            stop1_compounds=["MEDIUM", "HARD"],
            stop2_laps=sorted(set(s2_cands)),
            stop2_compounds=["MEDIUM", "HARD"],
            models=sim_models,
            n_rollouts=min(n_rollouts, 250),
            seed=seed,
            top_k=6,
        )

    key_events.sort(key=lambda e: (e.lap_number, e.kind))
    return CaseStudyAuditBundle(
        slug=spec.slug,
        title=spec.title,
        subtitle=spec.subtitle,
        narrative_tag=spec.narrative_tag,
        session_key=race.spec.session_key,
        year=race.spec.year,
        circuit=race.circuit,
        total_laps=race.total_laps,
        has_rain=race.has_rain,
        target_driver_number=target_car_final.driver_number,
        target_driver_code=target_car_final.driver_code,
        target_team_name=target_car_final.team_name,
        decision_lap=spec.decision_lap,
        actual_pit_lap=spec.actual_pit_lap,
        actual_finish_position=target_car_final.live_position,
        scored_target_h5=scored_pts,
        scored_h5_summary=scored_summary,
        regret_curve=regret_curve,
        joint_strategy_options=joint_options,
        sim_grid=grid,
        lap_timeline=timeline,
        key_events=key_events,
    )
