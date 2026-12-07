import * as stylex from "@stylexjs/stylex";
import { createMemo, createSignal, For, Show } from "solid-js";
import { compoundColor } from "../lib/format";
import {
  computeCatchPassAndDefense,
  computeContingencyStrategyTree,
  computeDecisionAttribution,
  computePostRaceDebrief,
  computeTeammateDoubleStackAndPush,
  computeTyreDesk,
  computeUndercutOvercut,
  simulateMultiCarStrategyPlan,
  type MultiCarPlanSpec,
  type StrategyScenarioOverrides,
} from "../lib/pitwallWorkbench";
import { tokens } from "../styles/tokens.stylex";
import type {
  CaseStudyAuditBundle,
  DryCompound,
  PracticeIntelligenceBundle,
  QualifyingIntelligenceBundle,
} from "../types";

export interface StrategyDeskPanelProps {
  bundle: CaseStudyAuditBundle;
  practiceBundle: PracticeIntelligenceBundle | null;
  qualiBundle: QualifyingIntelligenceBundle | null;
  currentLap: number;
  targetDriverNumber: number;
  onSelectDriver: (dn: number) => void;
}

type DeskTab = "undercut" | "contingency" | "tyres" | "planner" | "debrief";

const s = stylex.create({
  panel: {
    display: "flex",
    flexDirection: "column",
    gap: "18px",
    padding: "20px",
    borderRadius: "10px",
    borderWidth: "1px",
    borderStyle: "solid",
    borderColor: tokens.borderSubtle,
    backgroundColor: tokens.bgSurface,
  },
  header: {
    display: "flex",
    flexWrap: "wrap",
    justifyContent: "space-between",
    alignItems: "center",
    gap: "12px",
  },
  title: {
    margin: 0,
    fontFamily: "var(--font-display)",
    fontSize: "19px",
    fontWeight: 700,
    letterSpacing: "-0.025em",
    color: tokens.textPrimary,
  },
  tabRow: {
    display: "flex",
    flexWrap: "wrap",
    gap: "6px",
  },
  tabBtn: {
    padding: "6px 13px",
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
  tabBtnActive: {
    backgroundColor: tokens.accentPapaya,
    borderColor: tokens.accentPapaya,
    color: "#ffffff",
  },
  grid2: {
    display: "grid",
    gridTemplateColumns: "repeat(auto-fit, minmax(280px, 1fr))",
    gap: "14px",
  },
  card: {
    padding: "16px",
    borderRadius: "8px",
    borderWidth: "1px",
    borderStyle: "solid",
    borderColor: tokens.borderSubtle,
    backgroundColor: tokens.bgPanel,
    display: "flex",
    flexDirection: "column",
    gap: "10px",
  },
  label: {
    fontFamily: "var(--font-mono)",
    fontSize: "10.5px",
    letterSpacing: "0.06em",
    textTransform: "uppercase",
    color: tokens.textMuted,
  },
  bigVal: {
    fontFamily: "var(--font-display)",
    fontSize: "20px",
    fontWeight: 700,
    color: tokens.textPrimary,
    fontVariantNumeric: "tabular-nums",
  },
  monoNote: {
    fontFamily: "var(--font-mono)",
    fontSize: "12px",
    color: tokens.textMuted,
    lineHeight: 1.5,
    fontVariantNumeric: "tabular-nums",
  },
  select: {
    padding: "6px 10px",
    borderRadius: "6px",
    borderWidth: "1px",
    borderStyle: "solid",
    borderColor: tokens.borderStrong,
    backgroundColor: tokens.bgSurface,
    color: tokens.textPrimary,
    fontFamily: "var(--font-mono)",
    fontSize: "12px",
  },
  tableWrap: {
    width: "100%",
    overflowX: "auto",
  },
  table: {
    width: "100%",
    borderCollapse: "collapse",
    fontFamily: "var(--font-mono)",
    fontSize: "11.5px",
  },
  th: {
    textAlign: "left",
    padding: "8px",
    borderBottomWidth: "1px",
    borderBottomStyle: "solid",
    borderBottomColor: tokens.borderSubtle,
    color: tokens.textMuted,
    fontSize: "10px",
    textTransform: "uppercase",
    whiteSpace: "nowrap",
  },
  td: {
    padding: "8px",
    borderBottomWidth: "1px",
    borderBottomStyle: "solid",
    borderBottomColor: tokens.borderSubtle,
    fontVariantNumeric: "tabular-nums",
    whiteSpace: "nowrap",
  },
  stintTrack: {
    display: "flex",
    alignItems: "center",
    gap: "3px",
    minWidth: "130px",
  },
  stintSeg: {
    height: "14px",
    borderRadius: "3px",
    display: "inline-flex",
    alignItems: "center",
    justifyContent: "center",
    fontSize: "9.5px",
    fontWeight: 700,
    color: "#050507",
    padding: "0 4px",
  },
  inputRow: {
    display: "flex",
    flexWrap: "wrap",
    gap: "8px",
    alignItems: "center",
  },
});

export function StrategyDeskPanel(props: StrategyDeskPanelProps) {
  const [activeTab, setActiveTab] = createSignal<DeskTab>("undercut");
  const [rivalNumber, setRivalNumber] = createSignal<number | null>(null);
  const [nextComp, setNextComp] = createSignal<DryCompound>("HARD");
  const [pushTargetLapOff, setPushTargetLapOff] = createSignal(2);

  // Multi-car strategy planner state
  const [egoStop1Lap, setEgoStop1Lap] = createSignal(18);
  const [egoStop1Comp, setEgoStop1Comp] = createSignal<DryCompound>("HARD");
  const [egoStop2Lap, setEgoStop2Lap] = createSignal<number | null>(null);
  const [egoStop2Comp, setEgoStop2Comp] = createSignal<DryCompound>("MEDIUM");
  const [rivalStop1Lap, setRivalStop1Lap] = createSignal(20);
  const [rivalStop1Comp, setRivalStop1Comp] = createSignal<DryCompound>("HARD");
  const [scLap, setScLap] = createSignal<number | null>(null);
  const [scMode, setScMode] = createSignal<"NONE" | "VSC" | "SC">("NONE");
  const [rainLap, setRainLap] = createSignal<number | null>(null);
  const [slowStopS, setSlowStopS] = createSignal(0);
  const [penaltyS, setPenaltyS] = createSignal(0);

  const currentCars = createMemo(() => {
    const causal = props.bundle.lap_timeline.filter(
      (f) => f.lap_number <= props.currentLap,
    );
    return causal[causal.length - 1]?.cars ?? [];
  });

  const activeRivalDn = createMemo(() => {
    const cars = currentCars();
    if (
      rivalNumber() !== null &&
      cars.some(
        (c) =>
          c.driver_number === rivalNumber() &&
          c.driver_number !== props.targetDriverNumber,
      )
    ) {
      return rivalNumber()!;
    }
    const egoIdx = cars.findIndex(
      (c) => c.driver_number === props.targetDriverNumber,
    );
    const neighbor = egoIdx > 0 ? cars[egoIdx - 1] : (cars[1] ?? cars[0]);
    return neighbor?.driver_number ?? props.targetDriverNumber;
  });

  const undercut = createMemo(() =>
    computeUndercutOvercut(
      props.bundle,
      props.currentLap,
      props.targetDriverNumber,
      activeRivalDn(),
      nextComp(),
    ),
  );

  const catchDefense = createMemo(() =>
    computeCatchPassAndDefense(
      props.bundle,
      props.currentLap,
      props.targetDriverNumber,
    ),
  );

  const teammateAndPush = createMemo(() =>
    computeTeammateDoubleStackAndPush(
      props.bundle,
      props.currentLap,
      props.targetDriverNumber,
      activeRivalDn(),
      Math.min(
        props.bundle.total_laps - 1,
        props.currentLap + pushTargetLapOff(),
      ),
    ),
  );

  const tyreDesk = createMemo(() =>
    computeTyreDesk(
      props.bundle,
      props.practiceBundle,
      props.qualiBundle,
      props.currentLap,
    ),
  );

  const multiCarProj = createMemo(() => {
    const s1Lap = Math.max(props.currentLap + 1, egoStop1Lap());
    const egoStops: { lap: number; compound: DryCompound }[] = [
      { lap: s1Lap, compound: egoStop1Comp() },
    ];
    if (egoStop2Lap() !== null && egoStop2Lap()! > s1Lap) {
      egoStops.push({ lap: egoStop2Lap()!, compound: egoStop2Comp() });
    }
    const topRivals = currentCars()
      .filter((c) => c.driver_number !== props.targetDriverNumber)
      .slice(0, 3);
    const plans: MultiCarPlanSpec[] = [
      { driverNumber: props.targetDriverNumber, stops: egoStops },
      ...topRivals.map((rv, i) => ({
        driverNumber: rv.driver_number,
        stops: [
          {
            lap: Math.min(
              props.bundle.total_laps - 2,
              Math.max(props.currentLap + 1, rivalStop1Lap() + i),
            ),
            compound: rivalStop1Comp(),
          },
        ],
      })),
    ];
    const overrides: StrategyScenarioOverrides = {
      scLap: scMode() === "NONE" ? null : (scLap() ?? props.currentLap + 3),
      scMode: scMode(),
      rainOnsetLap: rainLap(),
      slowStopExtraS: slowStopS(),
      penaltyS: penaltyS(),
      wearSpikeMultiplier: 1,
    };
    return simulateMultiCarStrategyPlan(
      props.bundle,
      props.currentLap,
      plans,
      overrides,
      props.targetDriverNumber,
    );
  });

  const debrief = createMemo(() => computePostRaceDebrief(props.bundle));

  const contingencyTree = createMemo(() =>
    computeContingencyStrategyTree(
      props.bundle,
      props.currentLap,
      props.targetDriverNumber,
      activeRivalDn(),
      nextComp(),
    ),
  );

  const decisionAttribution = createMemo(() =>
    computeDecisionAttribution(
      props.bundle,
      props.currentLap,
      props.targetDriverNumber,
      activeRivalDn(),
      nextComp(),
    ),
  );

  return (
    <section
      id="strategy-workbench"
      {...stylex.attrs(s.panel)}
      aria-label="Pitwall strategy workbench"
    >
      <div {...stylex.attrs(s.header)}>
        <h3 {...stylex.attrs(s.title)}>Race strategy & tyre desk</h3>
        <div
          {...stylex.attrs(s.tabRow)}
          role="tablist"
          aria-label="Strategy desk views"
        >
          {(
            [
              ["undercut", "Undercut & Battles"],
              ["contingency", "Contingency Tree"],
              ["tyres", "Tyres & Stint Matrix"],
              ["planner", "Multi-Car Planner"],
              ["debrief", "Post-Race Debrief"],
            ] as const
          ).map(([id, label]) => (
            <button
              id={`strategy-tab-${id}`}
              type="button"
              role="tab"
              aria-selected={activeTab() === id ? "true" : "false"}
              {...stylex.attrs(s.tabBtn, activeTab() === id && s.tabBtnActive)}
              onClick={() => setActiveTab(id)}
            >
              {label}
            </button>
          ))}
        </div>
      </div>

      {/* TAB 1: UNDERCUT & BATTLES */}
      <Show when={activeTab() === "undercut"}>
        <div id="tab-undercut-battles" {...stylex.attrs(s.grid2)}>
          <div {...stylex.attrs(s.card)}>
            <span {...stylex.attrs(s.label)}>
              Undercut vs Overcut calculator
            </span>
            <div {...stylex.attrs(s.inputRow)}>
              <select
                aria-label="Target rival"
                {...stylex.attrs(s.select)}
                value={String(activeRivalDn())}
                onChange={(e) => setRivalNumber(Number(e.currentTarget.value))}
              >
                <For
                  each={currentCars().filter(
                    (c) => c.driver_number !== props.targetDriverNumber,
                  )}
                >
                  {(c) => (
                    <option value={c.driver_number}>
                      P{c.live_position} {c.driver_code} ({c.compound[0]}{" "}
                      {c.tyre_age}L)
                    </option>
                  )}
                </For>
              </select>
              <select
                aria-label="Next tyre compound"
                {...stylex.attrs(s.select)}
                value={nextComp()}
                onChange={(e) =>
                  setNextComp(e.currentTarget.value as DryCompound)
                }
              >
                <option value="SOFT">Soft</option>
                <option value="MEDIUM">Medium</option>
                <option value="HARD">Hard</option>
              </select>
            </div>
            <div {...stylex.attrs(s.bigVal)}>
              Undercut {undercut().undercutNetGainS >= 0 ? "+" : ""}
              {undercut().undercutNetGainS.toFixed(2)}s vs Overcut{" "}
              {undercut().overcutNetGainS >= 0 ? "+" : ""}
              {undercut().overcutNetGainS.toFixed(2)}s
            </div>
            <div {...stylex.attrs(s.monoNote)}>{undercut().verdict}</div>
            <div {...stylex.attrs(s.monoNote)}>
              Crossover:{" "}
              {undercut().crossoverLap
                ? `Lap ${undercut().crossoverLap}`
                : "Stay out"}{" "}
              · Cover deadline: Lap {undercut().coverLapDeadline} · 1-stop
              window: L{undercut().optimalOneStopWindow[0]}–L
              {undercut().optimalOneStopWindow[1]}
            </div>
          </div>

          <div {...stylex.attrs(s.card)}>
            <span {...stylex.attrs(s.label)}>
              Catch, pass & defense countdown
            </span>
            <div {...stylex.attrs(s.bigVal)}>
              {catchDefense().carAheadCode
                ? `Ahead ${catchDefense().carAheadCode} (+${catchDefense().gapAheadS?.toFixed(2)}s)`
                : "Leading on track"}
            </div>
            <div {...stylex.attrs(s.monoNote)}>
              Closing rate:{" "}
              {catchDefense().closingRateAheadSPerLap >= 0 ? "+" : ""}
              {catchDefense().closingRateAheadSPerLap.toFixed(3)} s/L · DRS
              window:{" "}
              {catchDefense().lapsToDrs !== null
                ? `${catchDefense().lapsToDrs} laps`
                : "Not closing"}{" "}
              · Pass odds:{" "}
              {(catchDefense().passProbBeforeFinish * 100).toFixed(0)}%
            </div>
            <div {...stylex.attrs(s.monoNote)}>
              Defense risk [{catchDefense().defenseRiskLevel}]:{" "}
              {catchDefense().carBehindCode
                ? `${catchDefense().carBehindCode} -${catchDefense().gapBehindS?.toFixed(2)}s (${catchDefense().lapsUntilAttacked !== null ? `DRS in ${catchDefense().lapsUntilAttacked}L` : "stable gap"})`
                : "Clear behind"}
            </div>
          </div>

          <div {...stylex.attrs(s.card)}>
            <span {...stylex.attrs(s.label)}>
              Teammate double-stack & pace to clear
            </span>
            <div {...stylex.attrs(s.bigVal)}>
              {teammateAndPush().doubleStackConflict
                ? `Double-stack alert (+${teammateAndPush().doubleStackDelayS.toFixed(1)}s cost)`
                : "Pit spacing clear"}
            </div>
            <div {...stylex.attrs(s.monoNote)}>
              {teammateAndPush().doubleStackNote}
            </div>
            <label {...stylex.attrs(s.monoNote)}>
              Target pit horizon (+{pushTargetLapOff()} laps):
              <input
                type="range"
                min="1"
                max="10"
                value={String(pushTargetLapOff())}
                onInput={(e) =>
                  setPushTargetLapOff(Number(e.currentTarget.value))
                }
                style={{ "margin-left": "8px" }}
              />
            </label>
            <div {...stylex.attrs(s.monoNote)}>
              {teammateAndPush().clearSummary}
            </div>
          </div>
        </div>
      </Show>

      {/* TAB 2: CONTINGENCY STRATEGY TREE & DECISION ATTRIBUTION */}
      <Show when={activeTab() === "contingency"}>
        <div
          id="tab-contingency-tree"
          style={{ display: "flex", "flex-direction": "column", gap: "14px" }}
        >
          <div {...stylex.attrs(s.grid2)}>
            <For each={contingencyTree().plans}>
              {(plan) => (
                <div {...stylex.attrs(s.card)}>
                  <span {...stylex.attrs(s.label)}>{plan.label}</span>
                  <div {...stylex.attrs(s.bigVal)}>{plan.headline}</div>
                  <div {...stylex.attrs(s.monoNote)}>
                    Projected finish P{plan.projectedFinishPos} ·{" "}
                    {plan.expectedPoints.toFixed(1)} expected pts · Rejoin P
                    {plan.exitPos} ({plan.exitTraffic})
                  </div>
                  <div {...stylex.attrs(s.monoNote)}>{plan.rationale}</div>
                </div>
              )}
            </For>
          </div>

          <div {...stylex.attrs(s.grid2)}>
            <div {...stylex.attrs(s.card)}>
              <span {...stylex.attrs(s.label)}>
                Why {decisionAttribution().recommendation} is favored
              </span>
              <div {...stylex.attrs(s.bigVal)}>
                {decisionAttribution().recommendation} (
                {decisionAttribution().netGainPoints >= 0 ? "+" : ""}
                {decisionAttribution().netGainPoints.toFixed(2)} pts /{" "}
                {decisionAttribution().netGainSeconds >= 0 ? "+" : ""}
                {decisionAttribution().netGainSeconds.toFixed(2)}s)
              </div>
              <div
                style={{
                  display: "flex",
                  "flex-direction": "column",
                  gap: "8px",
                  "margin-top": "4px",
                }}
              >
                <For each={decisionAttribution().drivers}>
                  {(drv) => {
                    const barPct = Math.min(
                      100,
                      Math.round(Math.abs(drv.deltaSeconds) * 20),
                    );
                    const isPos = drv.deltaSeconds >= 0;
                    return (
                      <div
                        style={{
                          display: "flex",
                          "flex-direction": "column",
                          gap: "3px",
                        }}
                      >
                        <div
                          {...stylex.attrs(s.monoNote)}
                          style={{
                            display: "flex",
                            "justify-content": "space-between",
                            color: "var(--text-primary)",
                          }}
                        >
                          <span>{drv.label}</span>
                          <span
                            style={{
                              color: isPos ? "#00d084" : "#f5a623",
                              "font-weight": 700,
                            }}
                          >
                            {isPos ? "+" : ""}
                            {drv.deltaSeconds.toFixed(2)}s (
                            {drv.deltaPoints >= 0 ? "+" : ""}
                            {drv.deltaPoints.toFixed(2)} pts)
                          </span>
                        </div>
                        <div
                          style={{
                            height: "6px",
                            "border-radius": "999px",
                            "background-color": "rgba(255,255,255,0.08)",
                            overflow: "hidden",
                          }}
                        >
                          <div
                            style={{
                              width: `${Math.max(6, barPct)}%`,
                              height: "100%",
                              "background-color": isPos ? "#00d084" : "#f5a623",
                            }}
                          />
                        </div>
                        <div
                          {...stylex.attrs(s.monoNote)}
                          style={{ "font-size": "11px" }}
                        >
                          {drv.summary}
                        </div>
                      </div>
                    );
                  }}
                </For>
              </div>
            </div>

            <div {...stylex.attrs(s.card)}>
              <span {...stylex.attrs(s.label)}>
                Safety Car, cover & crossover triggers
              </span>
              <div {...stylex.attrs(s.bigVal)}>
                SC odds: {contingencyTree().scNext5ProbPct}% next 5L ·{" "}
                {contingencyTree().scRemainingProbPct}% race
              </div>
              <div {...stylex.attrs(s.monoNote)}>
                Full SC immediate box window:{" "}
                {contingencyTree().scSweetSpotLaps
                  ? `L${contingencyTree().scSweetSpotLaps![0]}–L${contingencyTree().scSweetSpotLaps![1]}`
                  : "Hold track position"}
                {" · "}VSC window:{" "}
                {contingencyTree().vscSweetSpotLaps
                  ? `L${contingencyTree().vscSweetSpotLaps![0]}–L${contingencyTree().vscSweetSpotLaps![1]}`
                  : "Marginal"}
              </div>
              <div {...stylex.attrs(s.monoNote)}>
                <strong>Cover rule:</strong>{" "}
                {contingencyTree().coverTriggerRule}
              </div>
              <div {...stylex.attrs(s.monoNote)}>
                <strong>Rain crossover:</strong>{" "}
                {contingencyTree().wetCrossoverRule}
              </div>
              <div {...stylex.attrs(s.tableWrap)}>
                <table {...stylex.attrs(s.table)}>
                  <thead>
                    <tr>
                      <th {...stylex.attrs(s.th)}>Lap</th>
                      <th {...stylex.attrs(s.th)}>Under SC</th>
                      <th {...stylex.attrs(s.th)}>Under VSC</th>
                    </tr>
                  </thead>
                  <tbody>
                    <For each={contingencyTree().triggerWindow.slice(0, 8)}>
                      {(cell) => (
                        <tr>
                          <td {...stylex.attrs(s.td)}>L{cell.lap}</td>
                          <td
                            {...stylex.attrs(s.td)}
                            style={{
                              color:
                                cell.scCall === "BOX NOW"
                                  ? "#00d084"
                                  : "#9298a6",
                            }}
                          >
                            {cell.scCall} ({cell.scBoxDeltaPts >= 0 ? "+" : ""}
                            {cell.scBoxDeltaPts.toFixed(1)} pts)
                          </td>
                          <td
                            {...stylex.attrs(s.td)}
                            style={{
                              color:
                                cell.vscCall === "BOX NOW"
                                  ? "#00d084"
                                  : "#9298a6",
                            }}
                          >
                            {cell.vscCall} (
                            {cell.vscBoxDeltaPts >= 0 ? "+" : ""}
                            {cell.vscBoxDeltaPts.toFixed(1)} pts)
                          </td>
                        </tr>
                      )}
                    </For>
                  </tbody>
                </table>
              </div>
            </div>
          </div>
        </div>
      </Show>

      {/* TAB 3: TYRES & STINT MATRIX */}
      <Show when={activeTab() === "tyres"}>
        <div
          id="tab-tyre-matrix"
          style={{ display: "flex", "flex-direction": "column", gap: "14px" }}
        >
          <div {...stylex.attrs(s.grid2)}>
            <div {...stylex.attrs(s.card)}>
              <span {...stylex.attrs(s.label)}>
                Fuel-corrected compound degradation
              </span>
              <svg
                viewBox="0 0 360 150"
                width="100%"
                height="140"
                role="img"
                aria-label="Tyre degradation curves"
              >
                <For each={tyreDesk().degCurves}>
                  {(curve) => {
                    const path = curve.points
                      .map((pt, i) => {
                        const x = 32 + (pt.tyreAge / 38) * 310;
                        const y =
                          128 -
                          Math.max(0, Math.min(4.5, pt.deltaS + 0.6)) * 24;
                        return `${i === 0 ? "M" : "L"}${x.toFixed(1)},${y.toFixed(1)}`;
                      })
                      .join(" ");
                    return (
                      <path
                        d={path}
                        fill="none"
                        stroke={compoundColor(curve.compound)}
                        stroke-width="2.2"
                      />
                    );
                  }}
                </For>
                <text
                  x="32"
                  y="144"
                  fill="#9298a6"
                  font-size="9.5"
                  font-family="monospace"
                >
                  0L
                </text>
                <text
                  x="175"
                  y="144"
                  fill="#9298a6"
                  font-size="9.5"
                  font-family="monospace"
                >
                  19L
                </text>
                <text
                  x="326"
                  y="144"
                  fill="#9298a6"
                  font-size="9.5"
                  font-family="monospace"
                >
                  38L
                </text>
              </svg>
            </div>

            <div {...stylex.attrs(s.card)}>
              <span {...stylex.attrs(s.label)}>
                Surface & wet/slick crossover
              </span>
              <div {...stylex.attrs(s.bigVal)}>
                Crossover margin {tyreDesk().wetCrossoverGapS.toFixed(1)}s/lap
              </div>
              <div {...stylex.attrs(s.monoNote)}>
                {tyreDesk().crossoverStatus}
              </div>
            </div>
          </div>

          <div {...stylex.attrs(s.tableWrap)}>
            <table {...stylex.attrs(s.table)}>
              <thead>
                <tr>
                  <th {...stylex.attrs(s.th)}>Pos / Driver</th>
                  <th {...stylex.attrs(s.th)}>Stint timeline</th>
                  <th {...stylex.attrs(s.th)}>Wear s/L</th>
                  <th {...stylex.attrs(s.th)}>3-lap cliff</th>
                  <th {...stylex.attrs(s.th)}>2-comp</th>
                  <th {...stylex.attrs(s.th)}>Weekend new S/M/H</th>
                  <th {...stylex.attrs(s.th)}>Traffic</th>
                </tr>
              </thead>
              <tbody>
                <For each={tyreDesk().matrix}>
                  {(row) => (
                    <tr
                      style={{ cursor: "pointer" }}
                      onClick={() => props.onSelectDriver(row.driverNumber)}
                    >
                      <td {...stylex.attrs(s.td)}>
                        P{row.position} <strong>{row.driverCode}</strong>
                      </td>
                      <td {...stylex.attrs(s.td)}>
                        <div {...stylex.attrs(s.stintTrack)}>
                          <For each={row.stints}>
                            {(st) => (
                              <span
                                {...stylex.attrs(s.stintSeg)}
                                style={{
                                  "background-color": compoundColor(
                                    st.compound,
                                  ),
                                  width: `${Math.max(22, st.laps * 2.2)}px`,
                                }}
                              >
                                {st.compound[0]}
                                {st.laps}
                              </span>
                            )}
                          </For>
                        </div>
                      </td>
                      <td {...stylex.attrs(s.td)}>
                        +{row.wearSlopeSPerLap.toFixed(3)}
                      </td>
                      <td {...stylex.attrs(s.td)}>
                        {Math.round(row.cliffRiskNext3 * 100)}% (
                        {row.lapsToCliff ?? 0}L left)
                      </td>
                      <td
                        {...stylex.attrs(s.td)}
                        style={{
                          color: row.twoCompoundCompliant
                            ? "#00d084"
                            : "#f5a623",
                        }}
                      >
                        {row.twoCompoundCompliant ? "Clear" : "Needs 2nd"}
                      </td>
                      <td {...stylex.attrs(s.td)}>
                        {row.allocation.remNewSoft}/
                        {row.allocation.remNewMedium}/
                        {row.allocation.remNewHard}
                      </td>
                      <td {...stylex.attrs(s.td)}>
                        {row.blueFlagTrafficLaps
                          ? `Lapped in ${row.blueFlagTrafficLaps}L`
                          : "Clear"}
                      </td>
                    </tr>
                  )}
                </For>
              </tbody>
            </table>
          </div>
        </div>
      </Show>

      {/* TAB 3: MULTI-CAR CUSTOM STRATEGY PLANNER */}
      <Show when={activeTab() === "planner"}>
        <div
          id="tab-multi-car-planner"
          style={{ display: "flex", "flex-direction": "column", gap: "14px" }}
        >
          <div {...stylex.attrs(s.grid2)}>
            <div {...stylex.attrs(s.card)}>
              <span {...stylex.attrs(s.label)}>
                Custom ego & rival pit plans
              </span>
              <div {...stylex.attrs(s.inputRow)}>
                <label {...stylex.attrs(s.monoNote)}>
                  Stop 1 Lap
                  <input
                    type="number"
                    min={props.currentLap + 1}
                    max={props.bundle.total_laps - 2}
                    value={egoStop1Lap()}
                    onInput={(e) =>
                      setEgoStop1Lap(Number(e.currentTarget.value))
                    }
                    {...stylex.attrs(s.select)}
                    style={{ width: "68px", "margin-left": "6px" }}
                  />
                </label>
                <select
                  aria-label="Stop 1 compound"
                  {...stylex.attrs(s.select)}
                  value={egoStop1Comp()}
                  onChange={(e) =>
                    setEgoStop1Comp(e.currentTarget.value as DryCompound)
                  }
                >
                  <option value="SOFT">Soft</option>
                  <option value="MEDIUM">Medium</option>
                  <option value="HARD">Hard</option>
                </select>
                <label {...stylex.attrs(s.monoNote)}>
                  2nd stop?
                  <input
                    type="checkbox"
                    checked={egoStop2Lap() !== null}
                    onChange={(e) =>
                      setEgoStop2Lap(
                        e.currentTarget.checked
                          ? Math.min(
                              props.bundle.total_laps - 3,
                              egoStop1Lap() + 14,
                            )
                          : null,
                      )
                    }
                    style={{ "margin-left": "6px" }}
                  />
                </label>
                <Show when={egoStop2Lap() !== null}>
                  <input
                    type="number"
                    min={egoStop1Lap() + 2}
                    max={props.bundle.total_laps - 1}
                    value={egoStop2Lap()!}
                    onInput={(e) =>
                      setEgoStop2Lap(Number(e.currentTarget.value))
                    }
                    {...stylex.attrs(s.select)}
                    style={{ width: "68px" }}
                  />
                  <select
                    aria-label="Stop 2 compound"
                    {...stylex.attrs(s.select)}
                    value={egoStop2Comp()}
                    onChange={(e) =>
                      setEgoStop2Comp(e.currentTarget.value as DryCompound)
                    }
                  >
                    <option value="SOFT">Soft</option>
                    <option value="MEDIUM">Medium</option>
                    <option value="HARD">Hard</option>
                  </select>
                </Show>
              </div>
              <div {...stylex.attrs(s.inputRow)}>
                <label {...stylex.attrs(s.monoNote)}>
                  Top rival pit lap
                  <input
                    type="number"
                    min={props.currentLap + 1}
                    max={props.bundle.total_laps - 2}
                    value={rivalStop1Lap()}
                    onInput={(e) =>
                      setRivalStop1Lap(Number(e.currentTarget.value))
                    }
                    {...stylex.attrs(s.select)}
                    style={{ width: "68px", "margin-left": "6px" }}
                  />
                </label>
                <select
                  aria-label="Rival stop compound"
                  {...stylex.attrs(s.select)}
                  value={rivalStop1Comp()}
                  onChange={(e) =>
                    setRivalStop1Comp(e.currentTarget.value as DryCompound)
                  }
                >
                  <option value="HARD">Hard</option>
                  <option value="MEDIUM">Medium</option>
                  <option value="SOFT">Soft</option>
                </select>
              </div>
            </div>

            <div {...stylex.attrs(s.card)}>
              <span {...stylex.attrs(s.label)}>Live scenario overrides</span>
              <div {...stylex.attrs(s.inputRow)}>
                <select
                  aria-label="Safety car override"
                  {...stylex.attrs(s.select)}
                  value={scMode()}
                  onChange={(e) => {
                    const v = e.currentTarget.value as "NONE" | "VSC" | "SC";
                    setScMode(v);
                    if (v !== "NONE" && scLap() === null)
                      setScLap(props.currentLap + 3);
                  }}
                >
                  <option value="NONE">No Safety Car override</option>
                  <option value="VSC">VSC override</option>
                  <option value="SC">Full Safety Car override</option>
                </select>
                <Show when={scMode() !== "NONE"}>
                  <input
                    type="number"
                    min={props.currentLap}
                    max={props.bundle.total_laps}
                    value={scLap() ?? props.currentLap + 3}
                    onInput={(e) => setScLap(Number(e.currentTarget.value))}
                    {...stylex.attrs(s.select)}
                    style={{ width: "68px" }}
                  />
                </Show>
                <select
                  aria-label="Rain override"
                  {...stylex.attrs(s.select)}
                  value={rainLap() ?? ""}
                  onChange={(e) =>
                    setRainLap(
                      e.currentTarget.value
                        ? Number(e.currentTarget.value)
                        : null,
                    )
                  }
                >
                  <option value="">Dry outlook</option>
                  <option value={props.currentLap + 5}>Rain in +5 laps</option>
                  <option value={props.currentLap + 10}>
                    Rain in +10 laps
                  </option>
                </select>
              </div>
              <div {...stylex.attrs(s.inputRow)}>
                <button
                  type="button"
                  {...stylex.attrs(s.tabBtn, slowStopS() > 0 && s.tabBtnActive)}
                  onClick={() => setSlowStopS((v) => (v > 0 ? 0 : 3.5))}
                >
                  Slow stop (+3.5s)
                </button>
                <button
                  type="button"
                  {...stylex.attrs(s.tabBtn, penaltyS() > 0 && s.tabBtnActive)}
                  onClick={() => setPenaltyS((v) => (v > 0 ? 0 : 5))}
                >
                  5s time penalty
                </button>
              </div>
              <div {...stylex.attrs(s.bigVal)}>{multiCarProj().headline}</div>
            </div>
          </div>

          <div {...stylex.attrs(s.tableWrap)}>
            <table {...stylex.attrs(s.table)}>
              <thead>
                <tr>
                  <th {...stylex.attrs(s.th)}>Projected</th>
                  <th {...stylex.attrs(s.th)}>Driver</th>
                  <th {...stylex.attrs(s.th)}>Plan</th>
                  <th {...stylex.attrs(s.th)}>Gap</th>
                  <th {...stylex.attrs(s.th)}>Win %</th>
                  <th {...stylex.attrs(s.th)}>Podium %</th>
                </tr>
              </thead>
              <tbody>
                <For each={multiCarProj().rows.slice(0, 10)}>
                  {(row) => (
                    <tr
                      style={{
                        "background-color":
                          row.driverNumber === props.targetDriverNumber
                            ? "rgba(255, 77, 0, 0.1)"
                            : "transparent",
                      }}
                    >
                      <td {...stylex.attrs(s.td)}>
                        P{row.projectedPos} (
                        {row.posDelta >= 0 ? `+${row.posDelta}` : row.posDelta})
                      </td>
                      <td {...stylex.attrs(s.td)}>
                        <strong>{row.driverCode}</strong>
                      </td>
                      <td {...stylex.attrs(s.td)}>{row.plannedStopsText}</td>
                      <td {...stylex.attrs(s.td)}>
                        {row.projectedGapS === 0
                          ? "Leader"
                          : `+${row.projectedGapS.toFixed(1)}s`}
                      </td>
                      <td {...stylex.attrs(s.td)}>
                        {(row.winProb * 100).toFixed(1)}%
                      </td>
                      <td {...stylex.attrs(s.td)}>
                        {(row.podiumProb * 100).toFixed(0)}%
                      </td>
                    </tr>
                  )}
                </For>
              </tbody>
            </table>
          </div>
        </div>
      </Show>

      {/* TAB 4: POST-RACE DEBRIEF */}
      <Show when={activeTab() === "debrief"}>
        <div id="tab-post-race-debrief" {...stylex.attrs(s.grid2)}>
          <div {...stylex.attrs(s.card)}>
            <span {...stylex.attrs(s.label)}>Causal pit-call debrief</span>
            <div {...stylex.attrs(s.bigVal)}>
              Actual P{debrief().actualFinishPos} · Pit{" "}
              {debrief().actualPitLap ? `Lap ${debrief().actualPitLap}` : "N/A"}{" "}
              vs Optimal{" "}
              {debrief().optimalPitLap
                ? `Lap ${debrief().optimalPitLap}`
                : "Stay out"}
            </div>
            <div {...stylex.attrs(s.monoNote)}>{debrief().verdict}</div>
          </div>
          <div {...stylex.attrs(s.card)}>
            <span {...stylex.attrs(s.label)}>Key turning points</span>
            <For each={debrief().turningPoints}>
              {(tp) => (
                <div {...stylex.attrs(s.monoNote)}>
                  <strong>Lap {tp.lap}</strong> [{tp.title}]: {tp.detail}
                </div>
              )}
            </For>
          </div>
        </div>
      </Show>
    </section>
  );
}
