import * as stylex from "@stylexjs/stylex";
import { createMemo, For, Show } from "solid-js";
import { compoundColor, formatTimingGap } from "../lib/format";
import { buildLiveAlertFeed } from "../lib/pitwallSignals";
import { computeTyreDesk } from "../lib/pitwallWorkbench";
import { tokens } from "../styles/tokens.stylex";
import type {
  CaseStudyAuditBundle,
  LiveRaceFieldForecast,
  PracticeIntelligenceBundle,
  QualifyingIntelligenceBundle,
} from "../types";

export interface EngineerTimingBoardProps {
  bundle: CaseStudyAuditBundle;
  practiceBundle: PracticeIntelligenceBundle | null;
  qualiBundle: QualifyingIntelligenceBundle | null;
  liveForecast: LiveRaceFieldForecast | null;
  currentLap: number;
  targetDriverNumber: number;
  onSelectDriver: (dn: number) => void;
  onJumpToLap: (lap: number) => void;
}

const s = stylex.create({
  panel: {
    display: "flex",
    flexDirection: "column",
    gap: "16px",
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
  riskChip: {
    padding: "5px 11px",
    borderRadius: "999px",
    borderWidth: "1px",
    borderStyle: "solid",
    borderColor: tokens.borderStrong,
    backgroundColor: tokens.bgPanel,
    fontFamily: "var(--font-mono)",
    fontSize: "11px",
    fontWeight: 600,
    color: tokens.textPrimary,
  },
  layout: {
    display: "grid",
    gridTemplateColumns: "minmax(0, 1.9fr) minmax(260px, 1fr)",
    gap: "16px",
    "@media (max-width: 1024px)": {
      gridTemplateColumns: "1fr",
    },
  },
  tableWrap: {
    width: "100%",
    overflowX: "auto",
    borderRadius: "8px",
    borderWidth: "1px",
    borderStyle: "solid",
    borderColor: tokens.borderSubtle,
    backgroundColor: tokens.bgPanel,
  },
  table: {
    width: "100%",
    borderCollapse: "collapse",
    fontFamily: "var(--font-mono)",
    fontSize: "11.5px",
  },
  th: {
    textAlign: "left",
    padding: "8px 9px",
    borderBottomWidth: "1px",
    borderBottomStyle: "solid",
    borderBottomColor: tokens.borderSubtle,
    color: tokens.textMuted,
    fontSize: "10px",
    textTransform: "uppercase",
    whiteSpace: "nowrap",
  },
  td: {
    padding: "7px 9px",
    borderBottomWidth: "1px",
    borderBottomStyle: "solid",
    borderBottomColor: tokens.borderSubtle,
    fontVariantNumeric: "tabular-nums",
    whiteSpace: "nowrap",
  },
  tickerCard: {
    padding: "14px",
    borderRadius: "8px",
    borderWidth: "1px",
    borderStyle: "solid",
    borderColor: tokens.borderSubtle,
    backgroundColor: tokens.bgPanel,
    display: "flex",
    flexDirection: "column",
    gap: "10px",
  },
  alertRow: {
    padding: "8px 10px",
    borderRadius: "6px",
    borderWidth: "1px",
    borderStyle: "solid",
    borderColor: tokens.borderSubtle,
    backgroundColor: tokens.bgSurface,
    textAlign: "left",
    cursor: "pointer",
    display: "flex",
    flexDirection: "column",
    gap: "3px",
  },
});

export function EngineerTimingBoard(props: EngineerTimingBoardProps) {
  const causalFrames = createMemo(() =>
    props.bundle.lap_timeline.filter((f) => f.lap_number <= props.currentLap),
  );
  const currentFrame = createMemo(
    () => causalFrames()[causalFrames().length - 1] ?? null,
  );
  const visibleEvents = createMemo(() =>
    props.bundle.key_events.filter((e) => e.lap_number <= props.currentLap),
  );
  const alerts = createMemo(() =>
    buildLiveAlertFeed(
      causalFrames(),
      props.targetDriverNumber,
      visibleEvents(),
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

  const tyreMap = createMemo(
    () => new Map(tyreDesk().matrix.map((m) => [m.driverNumber, m])),
  );
  const gridMap = createMemo(
    () =>
      new Map(
        (props.bundle.sim_grid?.cars ?? []).map((c) => [c.driver_number, c]),
      ),
  );
  const fcMap = createMemo(
    () =>
      new Map(
        (props.liveForecast?.drivers ?? []).map((d) => [d.driver_number, d]),
      ),
  );

  return (
    <section
      id="engineer-timing-board"
      {...stylex.attrs(s.panel)}
      aria-label="Engineer high-density timing board and race control ticker"
    >
      <div {...stylex.attrs(s.header)}>
        <h3 {...stylex.attrs(s.title)}>
          Pitwall timing board & race control ticker
        </h3>
        <div style={{ display: "flex", gap: "8px", "flex-wrap": "wrap" }}>
          <span {...stylex.attrs(s.riskChip)}>
            Lap {props.currentLap} / {props.bundle.total_laps} ·{" "}
            {currentFrame()?.track_status ?? "GREEN"}
          </span>
          <span {...stylex.attrs(s.riskChip)}>
            5-lap SC hazard:{" "}
            {currentFrame()?.sc_hazard_next5 !== null &&
            currentFrame()?.sc_hazard_next5 !== undefined
              ? `${(currentFrame()!.sc_hazard_next5! * 100).toFixed(1)}%`
              : "—"}
          </span>
        </div>
      </div>

      <div {...stylex.attrs(s.layout)}>
        <div {...stylex.attrs(s.tableWrap)}>
          <table {...stylex.attrs(s.table)}>
            <thead>
              <tr>
                <th {...stylex.attrs(s.th)}>Pos</th>
                <th {...stylex.attrs(s.th)}>Driver</th>
                <th {...stylex.attrs(s.th)}>Gap</th>
                <th {...stylex.attrs(s.th)}>Int</th>
                <th {...stylex.attrs(s.th)}>Tyre / Age</th>
                <th {...stylex.attrs(s.th)}>Trap</th>
                <th {...stylex.attrs(s.th)}>New S/M/H</th>
                <th {...stylex.attrs(s.th)}>Pit %</th>
                <th {...stylex.attrs(s.th)}>Cliff</th>
                <th {...stylex.attrs(s.th)}>Win %</th>
              </tr>
            </thead>
            <tbody>
              <For each={currentFrame()?.cars ?? []}>
                {(car, idx) => {
                  const all = currentFrame()?.cars ?? [];
                  const tm = tyreMap().get(car.driver_number);
                  const gm = gridMap().get(car.driver_number);
                  const fc = fcMap().get(car.driver_number);
                  const isFocus =
                    car.driver_number === props.targetDriverNumber;
                  return (
                    <tr
                      onClick={() => props.onSelectDriver(car.driver_number)}
                      style={{
                        cursor: "pointer",
                        "background-color": isFocus
                          ? "rgba(255, 77, 0, 0.11)"
                          : "transparent",
                      }}
                    >
                      <td {...stylex.attrs(s.td)}>
                        P{car.live_position}{" "}
                        <span style={{ color: "#9298a6" }}>
                          v{car.pit_corrected_position}
                        </span>
                      </td>
                      <td {...stylex.attrs(s.td)}>
                        <strong>{car.driver_code}</strong>
                      </td>
                      <td {...stylex.attrs(s.td)}>
                        {formatTimingGap(car, idx(), all, "leader")}
                      </td>
                      <td {...stylex.attrs(s.td)}>
                        {formatTimingGap(car, idx(), all, "interval")}
                      </td>
                      <td {...stylex.attrs(s.td)}>
                        <span
                          style={{
                            display: "inline-block",
                            width: "8px",
                            height: "8px",
                            "border-radius": "999px",
                            "background-color": compoundColor(car.compound),
                            "margin-right": "5px",
                          }}
                        />
                        {car.compound[0]} {car.tyre_age}L
                      </td>
                      <td {...stylex.attrs(s.td)}>
                        {gm ? `${gm.st_speed_kph.toFixed(0)}` : "—"}
                      </td>
                      <td {...stylex.attrs(s.td)}>
                        {tm
                          ? `${tm.allocation.remNewSoft}/${tm.allocation.remNewMedium}/${tm.allocation.remNewHard}`
                          : "—"}
                      </td>
                      <td {...stylex.attrs(s.td)}>
                        {car.pit_next_lap_prob !== null
                          ? `${Math.round(car.pit_next_lap_prob * 100)}%`
                          : "—"}
                      </td>
                      <td
                        {...stylex.attrs(s.td)}
                        style={{
                          color:
                            (tm?.cliffRiskNext3 ?? 0) >= 0.45
                              ? "#ff4d00"
                              : "#9298a6",
                        }}
                      >
                        {tm ? `${Math.round(tm.cliffRiskNext3 * 100)}%` : "—"}
                      </td>
                      <td {...stylex.attrs(s.td)}>
                        {fc ? `${(fc.prob_win * 100).toFixed(1)}%` : "—"}
                      </td>
                    </tr>
                  );
                }}
              </For>
            </tbody>
          </table>
        </div>

        <div {...stylex.attrs(s.tickerCard)}>
          <span
            style={{
              "font-family": "var(--font-mono)",
              "font-size": "10.5px",
              "text-transform": "uppercase",
              color: "#9298a6",
            }}
          >
            Race control & strategy ticker
          </span>
          <Show
            when={alerts().length > 0}
            fallback={
              <div style={{ color: "#9298a6", "font-size": "12px" }}>
                Green flag running cleanly up to Lap {props.currentLap}.
              </div>
            }
          >
            <For each={alerts()}>
              {(al) => (
                <button
                  type="button"
                  {...stylex.attrs(s.alertRow)}
                  onClick={() => props.onJumpToLap(al.lap)}
                >
                  <span
                    style={{
                      "font-family": "var(--font-mono)",
                      "font-size": "10.5px",
                      "font-weight": "700",
                      color:
                        al.severity === "critical"
                          ? "#ff2e4c"
                          : al.severity === "warn"
                            ? "#f5a623"
                            : "#00d084",
                    }}
                  >
                    L{al.lap} · {al.tag}
                  </span>
                  <span style={{ "font-size": "12px", color: "#f5f6f8" }}>
                    {al.message}
                  </span>
                </button>
              )}
            </For>
          </Show>
        </div>
      </div>
    </section>
  );
}
