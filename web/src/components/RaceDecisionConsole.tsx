import * as stylex from "@stylexjs/stylex";
import {
  createEffect,
  createMemo,
  createSignal,
  For,
  onSettled,
  Show,
} from "solid-js";
import {
  buildCausalGridAtLap,
  computeRejoinProjection,
} from "../lib/lapGridBuilder";
import {
  buildLiveAlertFeed,
  buildRadioCallFromDuel,
  buildRadioCallFromSweep,
  detectPitWindowBanner,
  detectUndercutThreat,
  pickClosestRival,
} from "../lib/pitwallSignals";
import { tokens } from "../styles/tokens.stylex";
import type {
  CaseStudyAuditBundle,
  DryCompound,
  IncidentScenarioId,
  LapTimelineFrame,
  LiveStatusResponse,
  NashPitDuelResult,
  PitWallMode,
  PitWindowRegretCurve,
  RadioCallSummary,
} from "../types";
import type {
  WasmNashDuelRequest,
  WasmNashDuelResponse,
  WasmSweepError,
  WasmSweepRequest,
  WasmSweepResponse,
} from "../workers/sim.worker";

interface RaceDecisionConsoleProps {
  bundle: CaseStudyAuditBundle;
  mode: PitWallMode;
  currentLap: number;
  liveLap: number;
  currentFrame: LapTimelineFrame | null;
  targetDriverNumber: number;
  liveStatus: LiveStatusResponse | null;
  activeScenario: IncidentScenarioId;
  onScenarioChange: (scenario: IncidentScenarioId) => void;
  onRadioCallUpdate: (call: RadioCallSummary | null) => void;
  onSelectRejoinOverlay: (pitLap: number | null, delayS: number) => void;
  onJumpToLap: (lap: number) => void;
}

const SCENARIO_BUTTONS: { id: IncidentScenarioId; label: string }[] = [
  { id: "baseline", label: "Baseline" },
  { id: "sc_now", label: "Safety Car now" },
  { id: "rival_boxes_now", label: "Rival boxes now" },
  { id: "slow_stop", label: "Slow stop (+2.0s)" },
  { id: "deg_spike", label: "Tyre wear (+25%)" },
];

const s = stylex.create({
  grid: {
    display: "grid",
    gridTemplateColumns: "minmax(0, 1.35fr) minmax(0, 0.85fr)",
    gap: "32px",
    alignItems: "start",
    "@media (max-width: 980px)": {
      gridTemplateColumns: "1fr",
      gap: "24px",
    },
  },
  col: {
    display: "flex",
    flexDirection: "column",
    gap: "16px",
  },
  topRow: {
    display: "flex",
    flexWrap: "wrap",
    justifyContent: "space-between",
    alignItems: "flex-end",
    gap: "12px",
  },
  heading: {
    margin: 0,
    fontFamily: "var(--font-display)",
    fontSize: "clamp(1.35rem, 2.2vw, 1.85rem)",
    fontWeight: 700,
    letterSpacing: "-0.03em",
    lineHeight: 1.12,
  },
  sub: {
    margin: "5px 0 0",
    fontSize: "14px",
    lineHeight: 1.55,
    color: tokens.textMuted,
    maxWidth: "60ch",
  },
  controlsRow: {
    display: "flex",
    flexWrap: "wrap",
    gap: "8px",
    alignItems: "center",
  },
  select: {
    padding: "6px 10px",
    borderRadius: "999px",
    borderWidth: "1px",
    borderStyle: "solid",
    borderColor: tokens.borderStrong,
    backgroundColor: tokens.bgSurface,
    color: tokens.textPrimary,
    fontFamily: "var(--font-mono)",
    fontSize: "11.5px",
    fontWeight: 600,
  },
  triggerBar: {
    display: "flex",
    flexWrap: "wrap",
    gap: "8px",
  },
  triggerBtn: {
    padding: "8px 14px",
    borderRadius: "999px",
    borderWidth: "1px",
    borderStyle: "solid",
    borderColor: tokens.borderStrong,
    backgroundColor: "transparent",
    color: tokens.textMuted,
    fontFamily: "var(--font-mono)",
    fontSize: "11.5px",
    fontWeight: 600,
    cursor: "pointer",
  },
  triggerBtnActive: {
    borderColor: tokens.accentPapaya,
    backgroundColor: tokens.accentPapaya,
    color: "#ffffff",
  },
  callPanel: {
    padding: "20px 22px",
    borderRadius: "12px",
    borderWidth: "1px",
    borderStyle: "solid",
    borderColor: tokens.borderSubtle,
    backgroundColor: tokens.bgSurface,
    display: "flex",
    flexDirection: "column",
    gap: "14px",
  },
  callHeader: {
    display: "flex",
    flexWrap: "wrap",
    justifyContent: "space-between",
    alignItems: "center",
    gap: "10px",
  },
  callStamp: {
    fontFamily: "var(--font-display)",
    fontSize: "clamp(1.25rem, 2.2vw, 1.65rem)",
    fontWeight: 700,
    letterSpacing: "-0.025em",
  },
  tonePapaya: { color: tokens.accentPapaya },
  toneAmber: { color: tokens.accentAmber },
  toneGreen: { color: tokens.accentGreen },
  toneBlue: { color: tokens.accentBlue },
  statusTag: {
    padding: "4px 10px",
    borderRadius: "999px",
    borderWidth: "1px",
    borderStyle: "solid",
    borderColor: tokens.borderStrong,
    fontFamily: "var(--font-mono)",
    fontSize: "11px",
    color: tokens.textMuted,
  },
  rationale: {
    margin: 0,
    fontSize: "14.5px",
    lineHeight: 1.55,
    color: tokens.textPrimary,
  },
  kpiStrip: {
    display: "grid",
    gridTemplateColumns: "repeat(auto-fit, minmax(135px, 1fr))",
    gap: "14px",
    paddingTop: "14px",
    borderTopWidth: "1px",
    borderTopStyle: "solid",
    borderTopColor: tokens.borderSubtle,
  },
  kpiLbl: {
    fontFamily: "var(--font-mono)",
    fontSize: "10.5px",
    letterSpacing: "0.05em",
    textTransform: "uppercase",
    color: tokens.textMuted,
  },
  kpiVal: {
    marginTop: "4px",
    fontFamily: "var(--font-mono)",
    fontSize: "15px",
    fontWeight: 700,
    color: tokens.textPrimary,
    fontVariantNumeric: "tabular-nums",
  },
  optionsRow: {
    display: "flex",
    flexWrap: "wrap",
    gap: "6px",
    paddingTop: "12px",
    borderTopWidth: "1px",
    borderTopStyle: "solid",
    borderTopColor: tokens.borderSubtle,
  },
  optBtn: {
    padding: "6px 11px",
    borderRadius: "8px",
    borderWidth: "1px",
    borderStyle: "solid",
    borderColor: tokens.borderSubtle,
    backgroundColor: "transparent",
    color: tokens.textMuted,
    fontFamily: "var(--font-mono)",
    fontSize: "11.5px",
    cursor: "pointer",
    fontVariantNumeric: "tabular-nums",
  },
  optBtnBest: {
    borderColor: tokens.accentPapaya,
    color: tokens.textPrimary,
  },
  footnote: {
    fontFamily: "var(--font-mono)",
    fontSize: "11px",
    color: tokens.textMuted,
  },
  sidePanel: {
    padding: "20px",
    borderRadius: "12px",
    borderWidth: "1px",
    borderStyle: "solid",
    borderColor: tokens.borderSubtle,
    backgroundColor: tokens.bgSurface,
    display: "flex",
    flexDirection: "column",
    gap: "14px",
  },
  sideTitle: {
    margin: 0,
    fontFamily: "var(--font-display)",
    fontSize: "16px",
    fontWeight: 700,
    letterSpacing: "-0.02em",
  },
  auditGrid: {
    display: "grid",
    gridTemplateColumns: "1fr 1fr",
    gap: "12px",
  },
  auditItem: {
    paddingTop: "10px",
    borderTopWidth: "1px",
    borderTopStyle: "solid",
    borderTopColor: tokens.borderSubtle,
  },
  alertRow: {
    display: "grid",
    gridTemplateColumns: "46px 76px 1fr",
    gap: "8px",
    alignItems: "baseline",
    padding: "8px 0",
    borderTopWidth: "1px",
    borderTopStyle: "solid",
    borderTopColor: tokens.borderSubtle,
    fontSize: "12.5px",
    lineHeight: 1.45,
  },
  alertLap: {
    fontFamily: "var(--font-mono)",
    fontSize: "11px",
    color: tokens.textMuted,
    fontVariantNumeric: "tabular-nums",
  },
  alertTagCrit: {
    fontFamily: "var(--font-mono)",
    fontSize: "10.5px",
    fontWeight: 700,
    color: tokens.accentPapaya,
  },
  alertTagWarn: {
    fontFamily: "var(--font-mono)",
    fontSize: "10.5px",
    fontWeight: 700,
    color: tokens.accentAmber,
  },
  alertTagInfo: {
    fontFamily: "var(--font-mono)",
    fontSize: "10.5px",
    fontWeight: 700,
    color: tokens.accentBlue,
  },
  eventChipRow: {
    display: "flex",
    flexWrap: "wrap",
    gap: "6px",
  },
  eventChip: {
    padding: "5px 10px",
    borderRadius: "999px",
    borderWidth: "1px",
    borderStyle: "solid",
    borderColor: tokens.borderStrong,
    backgroundColor: "transparent",
    color: tokens.textPrimary,
    fontFamily: "var(--font-mono)",
    fontSize: "11px",
    cursor: "pointer",
  },
  bannerBox: {
    padding: "10px 12px",
    borderRadius: "8px",
    borderWidth: "1px",
    borderStyle: "solid",
    borderColor: tokens.borderStrong,
    fontFamily: "var(--font-mono)",
    fontSize: "11.5px",
    display: "flex",
    justifyContent: "space-between",
    alignItems: "center",
    gap: "10px",
  },
});

export function RaceDecisionConsole(props: RaceDecisionConsoleProps) {
  const [nextCompound, setNextCompound] = createSignal<DryCompound>("HARD");
  const [rivalOverride, setRivalOverride] = createSignal<number | null>(null);
  const [workerReady, setWorkerReady] = createSignal(false);
  const [busy, setBusy] = createSignal(false);
  const [sweepRes, setSweepRes] = createSignal<PitWindowRegretCurve | null>(
    null,
  );
  const [duelRes, setDuelRes] = createSignal<NashPitDuelResult | null>(null);
  const [radioCall, setRadioCall] = createSignal<RadioCallSummary | null>(null);

  let worker: Worker | null = null;
  let reqSeq = 0;

  const activeCar = createMemo(() => {
    const fr = props.currentFrame;
    if (!fr) return null;
    return (
      fr.cars.find((c) => c.driver_number === props.targetDriverNumber) ??
      fr.cars[0] ??
      null
    );
  });

  const rivalCar = createMemo(() => {
    const fr = props.currentFrame;
    if (!fr) return null;
    const ov = rivalOverride();
    if (ov !== null && ov !== props.targetDriverNumber) {
      const found = fr.cars.find((c) => c.driver_number === ov);
      if (found) return found;
    }
    return pickClosestRival(fr, props.targetDriverNumber);
  });

  const undercutThreat = createMemo(() =>
    detectUndercutThreat(props.currentFrame, props.targetDriverNumber),
  );

  const visibleFrames = createMemo(() => {
    const cap = props.mode === "live" ? props.liveLap : props.currentLap;
    return props.bundle.lap_timeline.filter((f) => f.lap_number <= cap);
  });

  const visibleKeyEvents = createMemo(() => {
    const cap = props.mode === "live" ? props.liveLap : props.bundle.total_laps;
    return props.bundle.key_events.filter((e) => e.lap_number <= cap);
  });

  const liveAlerts = createMemo(() =>
    buildLiveAlertFeed(
      visibleFrames(),
      props.targetDriverNumber,
      visibleKeyEvents(),
    ),
  );

  const pitBanner = createMemo(() =>
    detectPitWindowBanner(
      props.currentLap,
      radioCall()?.recommendedLap ?? null,
    ),
  );

  const replayAudit = createMemo(() => {
    const rc = props.bundle.regret_curve;
    const actualIdx = rc.options.findIndex(
      (o) => o.candidate_pit_lap === rc.actual_pit_lap,
    );
    const actualOpt = actualIdx >= 0 ? rc.options[actualIdx] : null;
    const regretPts =
      actualIdx >= 0 ? (rc.regret_points_by_option[actualIdx] ?? 0) : 0;
    const probBetter =
      actualIdx >= 0
        ? (rc.prob_better_pos_than_actual_by_option[actualIdx] ?? 0)
        : 0;
    return {
      decisionLap: rc.decision_lap,
      bestLap: rc.best_pit_lap,
      bestPts: rc.best_expected_points,
      actualLap: props.bundle.actual_pit_lap,
      actualFinish: props.bundle.actual_finish_position,
      actualExpPts: actualOpt?.expected_points ?? null,
      regretPts,
      probBetterPct: probBetter * 100,
    };
  });

  onSettled(() => {
    const w = new Worker(new URL("../workers/sim.worker.ts", import.meta.url), {
      type: "module",
    });
    w.onmessage = (
      ev: MessageEvent<
        WasmSweepResponse | WasmNashDuelResponse | WasmSweepError
      >,
    ) => {
      const msg = ev.data;
      if (msg.requestId !== reqSeq) return;
      setBusy(false);
      if (!msg.ok) return;

      const pitLoss = props.bundle.sim_grid?.pit_lane_loss_s ?? 22.5;
      const effPitLoss =
        props.activeScenario === "slow_stop" ? pitLoss + 2.0 : pitLoss;

      if (msg.kind === "nash_duel") {
        setDuelRes(msg.duel);
        setSweepRes(null);
        const rejoin = computeRejoinProjection(
          props.currentFrame,
          props.targetDriverNumber,
          effPitLoss,
          0.6,
        );
        const call = buildRadioCallFromDuel(
          msg.duel,
          props.currentLap,
          nextCompound(),
          rejoin,
          msg.elapsedMs,
        );
        setRadioCall(call);
        props.onRadioCallUpdate(call);
        props.onSelectRejoinOverlay(call.recommendedLap, 0.6);
      } else {
        setSweepRes(msg.curve);
        setDuelRes(null);
        const bestOpt =
          msg.curve.options.find(
            (o) => o.candidate_pit_lap === msg.curve.best_pit_lap,
          ) ?? msg.curve.options[0];
        const delayS = bestOpt?.expected_traffic_delay_s ?? 0;
        const rejoin = computeRejoinProjection(
          props.currentFrame,
          props.targetDriverNumber,
          effPitLoss,
          delayS,
        );
        const call = buildRadioCallFromSweep(
          msg.curve,
          props.currentLap,
          nextCompound(),
          props.activeScenario,
          rejoin,
          msg.elapsedMs,
        );
        setRadioCall(call);
        props.onRadioCallUpdate(call);
        props.onSelectRejoinOverlay(call.recommendedLap, delayS);
      }
    };
    worker = w;
    setWorkerReady(true);
    return () => {
      setWorkerReady(false);
      w.terminate();
      worker = null;
    };
  });

  const runCurrentScenario = () => {
    if (!worker) return;
    const scenario = props.activeScenario;
    const built = buildCausalGridAtLap(
      props.bundle,
      props.currentLap,
      scenario,
    );
    if (!built) return;
    const { grid, perturbation } = built;
    const lap = grid.decision_lap;
    const maxPitLap = Math.max(lap + 1, grid.total_laps - 2);
    const cands = [lap + 1, lap + 2, lap + 4, lap + 6].filter(
      (l) => l <= maxPitLap,
    );
    if (cands.length === 0) cands.push(maxPitLap);

    reqSeq += 1;
    setBusy(true);
    const scenarioKey = `${scenario}:${lap}:${props.targetDriverNumber}:${nextCompound()}`;

    if (scenario === "rival_boxes_now") {
      const riv = rivalCar();
      const rivalDn =
        riv?.driver_number ??
        grid.cars.find((c) => c.driver_number !== props.targetDriverNumber)
          ?.driver_number ??
        props.targetDriverNumber;
      const req: WasmNashDuelRequest = {
        kind: "nash_duel",
        requestId: reqSeq,
        scenarioKey,
        grid,
        egoDriverNumber: props.targetDriverNumber,
        rivalDriverNumber: rivalDn,
        candidatePitLaps: cands.slice(0, 4),
        nextCompound: nextCompound(),
        perturbation,
        nRollouts: 140,
        seed: 42,
      };
      worker.postMessage(req);
      return;
    }

    const req: WasmSweepRequest = {
      kind: "sweep",
      requestId: reqSeq,
      scenarioKey,
      grid,
      driverNumber: props.targetDriverNumber,
      candidatePitLaps: cands,
      nextCompound: nextCompound(),
      actualPitLap:
        props.mode === "replay" ? props.bundle.actual_pit_lap : null,
      stop2Laps: null,
      stop2Compounds: null,
      includeJoint: false,
      includeSensitivity: false,
      perturbation,
      nRollouts: 180,
      seed: 42,
    };
    worker.postMessage(req);
  };

  createEffect(
    () =>
      [
        workerReady(),
        props.bundle.slug,
        props.currentLap,
        props.targetDriverNumber,
        props.activeScenario,
        nextCompound(),
        rivalOverride(),
      ] as const,
    ([ready]) => {
      if (ready) runCurrentScenario();
    },
  );

  const openf1BannerText = createMemo(() => {
    const st = props.liveStatus;
    if (!st) {
      return "Live wall-clock simulator active. Future laps stay locked until reached.";
    }
    return st.message;
  });

  return (
    <div id="decision-console" {...stylex.attrs(s.grid)}>
      {/* Left Column: One-Click Incident Triggers & Radio Call */}
      <div {...stylex.attrs(s.col)}>
        <div {...stylex.attrs(s.topRow)}>
          <div>
            <h2 {...stylex.attrs(s.heading)}>
              {activeCar()?.driver_code ?? props.bundle.target_driver_code} Lap{" "}
              {props.currentLap} decision console
            </h2>
            <p {...stylex.attrs(s.sub)}>
              Test a Safety Car, rival undercut, slow pit stop, or tyre wear
              spike from the current lap order. Every call simulates 20 coupled
              cars using only data completed up to Lap {props.currentLap}.
            </p>
          </div>

          <div {...stylex.attrs(s.controlsRow)}>
            <select
              aria-label="Next compound"
              value={nextCompound()}
              {...stylex.attrs(s.select)}
              onChange={(e) =>
                setNextCompound(e.currentTarget.value as DryCompound)
              }
            >
              <option value="HARD">Next: Hard</option>
              <option value="MEDIUM">Next: Medium</option>
              <option value="SOFT">Next: Soft</option>
            </select>

            <Show
              when={props.currentFrame && props.currentFrame.cars.length > 1}
            >
              <select
                aria-label="Rival car"
                value={String(rivalCar()?.driver_number ?? "")}
                {...stylex.attrs(s.select)}
                onChange={(e) =>
                  setRivalOverride(Number(e.currentTarget.value))
                }
              >
                <For
                  each={(props.currentFrame?.cars ?? []).filter(
                    (c) => c.driver_number !== props.targetDriverNumber,
                  )}
                >
                  {(c) => (
                    <option value={String(c.driver_number)}>
                      Rival: P{c.live_position} {c.driver_code}
                    </option>
                  )}
                </For>
              </select>
            </Show>
          </div>
        </div>

        <div
          {...stylex.attrs(s.triggerBar)}
          role="group"
          aria-label="Race incident triggers"
        >
          <For each={SCENARIO_BUTTONS}>
            {(btn) => (
              <button
                type="button"
                id={`trigger-${btn.id}`}
                aria-pressed={
                  props.activeScenario === btn.id ? "true" : "false"
                }
                {...stylex.attrs(
                  s.triggerBtn,
                  props.activeScenario === btn.id && s.triggerBtnActive,
                )}
                onClick={() => props.onScenarioChange(btn.id)}
              >
                {btn.label}
              </button>
            )}
          </For>
        </div>

        <div id="radio-call-panel" {...stylex.attrs(s.callPanel)}>
          <Show
            when={radioCall()}
            fallback={
              <span {...stylex.attrs(s.footnote)}>
                Running 20-car simulation...
              </span>
            }
          >
            {(call) => (
              <>
                <div {...stylex.attrs(s.callHeader)}>
                  <div
                    {...stylex.attrs(
                      s.callStamp,
                      call().tone === "papaya" && s.tonePapaya,
                      call().tone === "amber" && s.toneAmber,
                      call().tone === "green" && s.toneGreen,
                      call().tone === "blue" && s.toneBlue,
                    )}
                  >
                    {call().stamp}
                  </div>
                  <span {...stylex.attrs(s.statusTag)}>
                    {busy()
                      ? "Updating..."
                      : `${call().runtimeMs.toFixed(0)} ms`}
                  </span>
                </div>

                <p {...stylex.attrs(s.rationale)}>{call().rationale}</p>

                <div {...stylex.attrs(s.kpiStrip)}>
                  <div>
                    <div {...stylex.attrs(s.kpiLbl)}>Points vs stay out</div>
                    <div {...stylex.attrs(s.kpiVal)}>
                      {call().deltaPtsVsStayOut >= 0 ? "+" : ""}
                      {call().deltaPtsVsStayOut.toFixed(2)} pts
                    </div>
                  </div>
                  <div>
                    <div {...stylex.attrs(s.kpiLbl)}>Projected rejoin</div>
                    <div {...stylex.attrs(s.kpiVal)}>
                      {call().rejoin?.summary ?? "—"}
                    </div>
                  </div>
                  <div>
                    <div {...stylex.attrs(s.kpiLbl)}>Finish range</div>
                    <div {...stylex.attrs(s.kpiVal)}>{call().finishRange}</div>
                  </div>
                  <div>
                    <div {...stylex.attrs(s.kpiLbl)}>
                      {call().probAheadPct !== null
                        ? "Ahead of rival"
                        : "Pit window"}
                    </div>
                    <div {...stylex.attrs(s.kpiVal)}>
                      {call().probAheadPct !== null
                        ? `${call().probAheadPct!.toFixed(0)}%`
                        : pitBanner().status === "BOX_NOW"
                          ? "Open now"
                          : pitBanner().status === "OPEN"
                            ? "Opening"
                            : "Closed"}
                    </div>
                  </div>
                </div>

                <Show when={sweepRes()}>
                  {(curve) => (
                    <div {...stylex.attrs(s.optionsRow)}>
                      <For each={curve().options}>
                        {(opt) => {
                          const isBest =
                            opt.candidate_pit_lap === curve().best_pit_lap;
                          return (
                            <button
                              type="button"
                              {...stylex.attrs(
                                s.optBtn,
                                isBest && s.optBtnBest,
                              )}
                              onClick={() =>
                                props.onSelectRejoinOverlay(
                                  opt.candidate_pit_lap,
                                  opt.expected_traffic_delay_s,
                                )
                              }
                            >
                              {opt.candidate_pit_lap !== null
                                ? `Lap ${opt.candidate_pit_lap}`
                                : "Stay out"}{" "}
                              · {opt.expected_points.toFixed(2)} pts
                            </button>
                          );
                        }}
                      </For>
                    </div>
                  )}
                </Show>

                <Show when={duelRes()}>
                  {(duel) => (
                    <div {...stylex.attrs(s.footnote)}>
                      Two-car Nash equilibrium: {duel().ego_driver_code}{" "}
                      {duel().nash_ego_expected_points.toFixed(2)} pts against{" "}
                      {duel().rival_driver_code}{" "}
                      {duel().nash_rival_expected_points.toFixed(2)} pts.
                    </div>
                  )}
                </Show>
              </>
            )}
          </Show>
        </div>
      </div>

      {/* Right Column: Mode-Adaptive Replay Audit or Live Race Day Feed */}
      <div {...stylex.attrs(s.sidePanel)}>
        <Show
          when={props.mode === "replay"}
          fallback={
            <>
              <h3 {...stylex.attrs(s.sideTitle)}>Live race day monitor</h3>
              <div {...stylex.attrs(s.footnote)}>{openf1BannerText()}</div>

              <div {...stylex.attrs(s.bannerBox)}>
                <span>{pitBanner().label}</span>
                <Show when={undercutThreat()}>
                  {(threat) => (
                    <button
                      type="button"
                      {...stylex.attrs(s.eventChip)}
                      onClick={() => {
                        setRivalOverride(threat().rival.driver_number);
                        props.onScenarioChange("rival_boxes_now");
                      }}
                    >
                      Cover {threat().rival.driver_code}
                    </button>
                  )}
                </Show>
              </div>

              <Show when={undercutThreat()}>
                {(threat) => (
                  <div {...stylex.attrs(s.alertRow)}>
                    <span {...stylex.attrs(s.alertLap)}>
                      L{props.currentLap}
                    </span>
                    <span {...stylex.attrs(s.alertTagCrit)}>UNDERCUT</span>
                    <span>{threat().label}</span>
                  </div>
                )}
              </Show>

              <div>
                <For
                  each={liveAlerts()}
                  fallback={
                    <div {...stylex.attrs(s.footnote)}>
                      No race control alerts yet up to Lap {props.liveLap}.
                      Advance the live clock to watch stops, wear spikes, and
                      Safety Cars trigger.
                    </div>
                  }
                >
                  {(al) => (
                    <div {...stylex.attrs(s.alertRow)}>
                      <span {...stylex.attrs(s.alertLap)}>L{al.lap}</span>
                      <span
                        {...stylex.attrs(
                          al.severity === "critical" && s.alertTagCrit,
                          al.severity === "warn" && s.alertTagWarn,
                          al.severity === "info" && s.alertTagInfo,
                        )}
                      >
                        {al.tag}
                      </span>
                      <span>{al.message}</span>
                    </div>
                  )}
                </For>
              </div>
            </>
          }
        >
          <h3 {...stylex.attrs(s.sideTitle)}>Post-race audit</h3>
          <div {...stylex.attrs(s.footnote)}>
            Compares what the model recommended at Lap{" "}
            {replayAudit().decisionLap} using zero future data against what the
            team actually executed.
          </div>

          <div {...stylex.attrs(s.auditGrid)}>
            <div {...stylex.attrs(s.auditItem)}>
              <div {...stylex.attrs(s.kpiLbl)}>
                Model call at Lap {replayAudit().decisionLap}
              </div>
              <div {...stylex.attrs(s.kpiVal)}>
                Lap {replayAudit().bestLap ?? "—"} ·{" "}
                {replayAudit().bestPts.toFixed(1)} pts
              </div>
            </div>
            <div {...stylex.attrs(s.auditItem)}>
              <div {...stylex.attrs(s.kpiLbl)}>Team actual stop</div>
              <div {...stylex.attrs(s.kpiVal)}>
                Lap {replayAudit().actualLap} · Finished P
                {replayAudit().actualFinish}
              </div>
            </div>
            <div {...stylex.attrs(s.auditItem)}>
              <div {...stylex.attrs(s.kpiLbl)}>Strategy regret</div>
              <div {...stylex.attrs(s.kpiVal)}>
                {replayAudit().regretPts > 0.05
                  ? `${replayAudit().regretPts.toFixed(2)} pts lost`
                  : "0.00 pts (optimal)"}
              </div>
            </div>
            <div {...stylex.attrs(s.auditItem)}>
              <div {...stylex.attrs(s.kpiLbl)}>Chance model beats actual</div>
              <div {...stylex.attrs(s.kpiVal)}>
                {replayAudit().probBetterPct.toFixed(0)}%
              </div>
            </div>
          </div>

          <div>
            <div {...stylex.attrs(s.kpiLbl)} style={{ "margin-bottom": "8px" }}>
              Jump to key race events
            </div>
            <div {...stylex.attrs(s.eventChipRow)}>
              <button
                type="button"
                {...stylex.attrs(s.eventChip)}
                onClick={() => props.onJumpToLap(props.bundle.decision_lap)}
              >
                Decision Lap {props.bundle.decision_lap}
              </button>
              <For each={visibleKeyEvents().slice(0, 6)}>
                {(ev) => (
                  <button
                    type="button"
                    {...stylex.attrs(s.eventChip)}
                    onClick={() => props.onJumpToLap(ev.lap_number)}
                  >
                    L{ev.lap_number} · {ev.label}
                  </button>
                )}
              </For>
            </div>
          </div>
        </Show>
      </div>
    </div>
  );
}
