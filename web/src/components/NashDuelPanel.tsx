import * as stylex from "@stylexjs/stylex";
import {
  createEffect,
  createMemo,
  createSignal,
  For,
  onCleanup,
  Show,
} from "solid-js";
import { tokens } from "../styles/tokens.stylex";
import type { DryCompound, NashPitDuelResult, SimInitialGrid } from "../types";
import type {
  WasmNashDuelRequest,
  WasmNashDuelResponse,
  WasmSweepError,
} from "../workers/sim.worker";

export interface NashDuelPanelProps {
  grid: SimInitialGrid | null;
  defaultEgoNumber: number;
}

const s = stylex.create({
  card: {
    borderRadius: "10px",
    borderWidth: "1px",
    borderStyle: "solid",
    borderColor: tokens.wallSimBorder,
    backgroundColor: tokens.bgSurface,
    padding: "16px",
    display: "flex",
    flexDirection: "column",
    gap: "14px",
  },
  head: {
    display: "flex",
    flexWrap: "wrap",
    justifyContent: "space-between",
    alignItems: "center",
    gap: "10px",
  },
  title: {
    margin: 0,
    fontFamily: "var(--font-display)",
    fontSize: "20px",
    fontWeight: 700,
    color: tokens.textPrimary,
  },
  sub: {
    margin: "2px 0 0",
    fontSize: "12.5px",
    color: tokens.textMuted,
  },
  badge: {
    padding: "4px 9px",
    borderRadius: "999px",
    backgroundColor: tokens.wallSimBg,
    borderWidth: "1px",
    borderStyle: "solid",
    borderColor: tokens.wallSimBorder,
    fontFamily: "var(--font-mono)",
    fontSize: "11px",
    fontWeight: 600,
    color: tokens.accentBlue,
  },
  ctrlRow: {
    display: "flex",
    flexWrap: "wrap",
    alignItems: "center",
    gap: "10px",
  },
  label: {
    display: "flex",
    flexDirection: "column",
    gap: "4px",
    fontSize: "11px",
    fontWeight: 600,
    color: tokens.textMuted,
    textTransform: "uppercase",
    letterSpacing: "0.05em",
  },
  select: {
    padding: "6px 10px",
    borderRadius: "6px",
    borderWidth: "1px",
    borderStyle: "solid",
    borderColor: tokens.borderStrong,
    backgroundColor: tokens.bgPanel,
    color: tokens.textPrimary,
    fontFamily: "var(--font-mono)",
    fontSize: "12px",
  },
  runBtn: {
    padding: "7px 14px",
    borderRadius: "6px",
    borderWidth: "1px",
    borderStyle: "solid",
    borderColor: tokens.accentBlue,
    backgroundColor: tokens.accentBlue,
    color: "#0b1120",
    fontSize: "12.5px",
    fontWeight: 700,
    cursor: "pointer",
    alignSelf: "flex-end",
  },
  kpiRow: {
    display: "grid",
    gridTemplateColumns: "repeat(auto-fit, minmax(195px, 1fr))",
    gap: "10px",
  },
  kpiBox: {
    padding: "10px 12px",
    borderRadius: "8px",
    borderWidth: "1px",
    borderStyle: "solid",
    borderColor: tokens.borderSubtle,
    backgroundColor: tokens.bgPanel,
  },
  kpiLabel: {
    fontSize: "10.5px",
    textTransform: "uppercase",
    letterSpacing: "0.06em",
    color: tokens.textSubtle,
  },
  kpiVal: {
    marginTop: "4px",
    fontFamily: "var(--font-mono)",
    fontSize: "15px",
    fontWeight: 700,
    color: tokens.textPrimary,
  },
  kpiHint: {
    marginTop: "2px",
    fontSize: "11.5px",
    color: tokens.textMuted,
  },
  tableWrap: {
    overflowX: "auto",
  },
  table: {
    width: "100%",
    borderCollapse: "collapse",
    fontFamily: "var(--font-mono)",
    fontSize: "12px",
  },
  th: {
    padding: "8px 10px",
    borderBottomWidth: "1px",
    borderBottomStyle: "solid",
    borderBottomColor: tokens.borderSubtle,
    color: tokens.textMuted,
    textAlign: "left",
    fontSize: "11px",
  },
  td: {
    padding: "8px 10px",
    borderBottomWidth: "1px",
    borderBottomStyle: "solid",
    borderBottomColor: tokens.borderSubtle,
    fontVariantNumeric: "tabular-nums",
  },
  tdHighlight: {
    backgroundColor: tokens.wallSimBg,
    outlineWidth: "1px",
    outlineStyle: "solid",
    outlineColor: tokens.accentBlue,
  },
  cellPts: {
    fontWeight: 700,
    color: tokens.textPrimary,
  },
  cellMeta: {
    fontSize: "10.5px",
    color: tokens.textMuted,
  },
});

export function NashDuelPanel(props: NashDuelPanelProps) {
  const sortedCars = createMemo(() =>
    props.grid
      ? [...props.grid.cars]
          .sort((a, b) => a.cum_time_s - b.cum_time_s)
          .slice(0, 10)
      : [],
  );

  const [egoNum, setEgoNum] = createSignal(props.defaultEgoNumber);
  const [rivalNum, setRivalNum] = createSignal<number>(0);
  const [compound, setCompound] = createSignal<DryCompound>("HARD");
  const [nRollouts, setNRollouts] = createSignal(160);
  const [duel, setDuel] = createSignal<NashPitDuelResult | null>(null);
  const [elapsedMs, setElapsedMs] = createSignal<number | null>(null);
  const [busy, setBusy] = createSignal(false);
  const [errorMsg, setErrorMsg] = createSignal<string | null>(null);

  let worker: Worker | null = null;
  let reqSeq = 0;

  onCleanup(() => {
    worker?.terminate();
    worker = null;
  });

  createEffect(
    () => [props.grid?.session_key, props.defaultEgoNumber] as const,
    () => {
      const cars = sortedCars();
      if (cars.length < 2) return;
      const egoExists = cars.some(
        (c) => c.driver_number === props.defaultEgoNumber,
      );
      const nextEgo = egoExists
        ? props.defaultEgoNumber
        : cars[0].driver_number;
      const nextRival =
        cars.find((c) => c.driver_number !== nextEgo)?.driver_number ??
        cars[1].driver_number;
      setEgoNum(nextEgo);
      setRivalNum(nextRival);
    },
  );

  const runDuel = () => {
    const grid = props.grid;
    if (!grid) return;
    const ego = egoNum();
    const rival = rivalNum();
    if (!ego || !rival || ego === rival) return;

    if (!worker) {
      worker = new Worker(
        new URL("../workers/sim.worker.ts", import.meta.url),
        { type: "module" },
      );
      worker.onmessage = (
        ev: MessageEvent<WasmNashDuelResponse | WasmSweepError>,
      ) => {
        const msg = ev.data;
        if (msg.requestId !== reqSeq) return;
        setBusy(false);
        if (msg.ok && msg.kind === "nash_duel") {
          setDuel(msg.duel);
          setElapsedMs(msg.elapsedMs);
          setErrorMsg(null);
        } else if (!msg.ok) {
          setErrorMsg(msg.error);
        }
      };
    }

    const d = grid.decision_lap;
    const cands: (number | null)[] = [d + 1, d + 2, d + 4, d + 6].filter(
      (l) => l < grid.total_laps - 1,
    );
    if (cands.length === 0) return;

    reqSeq += 1;
    setBusy(true);
    setErrorMsg(null);
    const req: WasmNashDuelRequest = {
      kind: "nash_duel",
      requestId: reqSeq,
      grid,
      egoDriverNumber: ego,
      rivalDriverNumber: rival,
      candidatePitLaps: cands,
      nextCompound: compound(),
      perturbation: {
        compound_offset_shift_s: 0,
        sc_hazard_multiplier: 1,
        rival_pit_multiplier: 1,
        stop_std_multiplier: 1,
      },
      nRollouts: nRollouts(),
      seed: 42,
    };
    worker.postMessage(req);
  };

  createEffect(
    () => [props.grid?.session_key, egoNum(), rivalNum(), compound()] as const,
    () => {
      if (
        props.grid &&
        egoNum() > 0 &&
        rivalNum() > 0 &&
        egoNum() !== rivalNum()
      ) {
        runDuel();
      }
    },
  );

  const cellAt = (i: number, j: number) => {
    const d = duel();
    if (!d) return null;
    const k = d.candidate_laps.length;
    return d.cells[i * k + j] ?? null;
  };

  return (
    <section
      {...stylex.attrs(s.card)}
      aria-label="Multi-Agent Nash Pit Duel Solver"
    >
      <div {...stylex.attrs(s.head)}>
        <div>
          <h2 {...stylex.attrs(s.title)}>
            Two-car Nash and Stackelberg pit solver
          </h2>
          <p {...stylex.attrs(s.sub)}>
            Pit calls depend on how the rival behind responds. Boxing early can
            undercut a rival on fresh tyres, or drop you into midfield traffic
            while they overcut. Each cell simulates 20 coupled cars on shared
            random scenarios to compute the Stackelberg sequential move, the
            mixed-strategy Nash equilibrium, and the two-car teammate split.
          </p>
        </div>
        <span {...stylex.attrs(s.badge)}>
          {busy()
            ? "SOLVING PAYOFF MATRIX..."
            : elapsedMs() !== null
              ? `SOLVED IN ${elapsedMs()!.toFixed(0)} ms`
              : "READY"}
        </span>
      </div>

      <div {...stylex.attrs(s.ctrlRow)}>
        <label {...stylex.attrs(s.label)}>
          Target car
          <select
            id="nash-ego-select"
            value={String(egoNum())}
            {...stylex.attrs(s.select)}
            onChange={(e) => setEgoNum(Number(e.currentTarget.value))}
          >
            <For each={sortedCars()}>
              {(c) => (
                <option
                  value={String(c.driver_number)}
                  selected={c.driver_number === egoNum()}
                >
                  {c.driver_code} ({c.team_name})
                </option>
              )}
            </For>
          </select>
        </label>

        <label {...stylex.attrs(s.label)}>
          Rival or teammate
          <select
            id="nash-rival-select"
            value={String(rivalNum())}
            {...stylex.attrs(s.select)}
            onChange={(e) => setRivalNum(Number(e.currentTarget.value))}
          >
            <For each={sortedCars()}>
              {(c) => (
                <option
                  value={String(c.driver_number)}
                  selected={c.driver_number === rivalNum()}
                >
                  {c.driver_code} ({c.team_name})
                </option>
              )}
            </For>
          </select>
        </label>

        <label {...stylex.attrs(s.label)}>
          Compound
          <select
            id="nash-compound-select"
            value={compound()}
            {...stylex.attrs(s.select)}
            onChange={(e) => setCompound(e.currentTarget.value as DryCompound)}
          >
            <option value="SOFT">SOFT</option>
            <option value="MEDIUM">MEDIUM</option>
            <option value="HARD">HARD</option>
          </select>
        </label>

        <label {...stylex.attrs(s.label)}>
          Rollouts
          <select
            value={String(nRollouts())}
            {...stylex.attrs(s.select)}
            onChange={(e) => setNRollouts(Number(e.currentTarget.value))}
          >
            <option value="80">80 shared runs</option>
            <option value="160">160 shared runs</option>
            <option value="320">320 shared runs</option>
          </select>
        </label>

        <button
          id="nash-run-btn"
          type="button"
          {...stylex.attrs(s.runBtn)}
          onClick={() => runDuel()}
        >
          Solve pit game
        </button>
      </div>

      <Show when={errorMsg()}>
        <p style={{ color: "#f87171", margin: 0, "font-size": "12px" }}>
          {errorMsg()}
        </p>
      </Show>

      <Show when={duel()}>
        {(d) => (
          <>
            <div {...stylex.attrs(s.kpiRow)}>
              <div {...stylex.attrs(s.kpiBox)}>
                <div {...stylex.attrs(s.kpiLabel)}>
                  Stackelberg sequential optimum
                </div>
                <div {...stylex.attrs(s.kpiVal)}>
                  {d().ego_driver_code} Lap {d().stackelberg_ego_lap},{" "}
                  {d().rival_driver_code} Lap{" "}
                  {d().stackelberg_rival_response_lap}
                </div>
                <div {...stylex.attrs(s.kpiHint)}>
                  Expected {d().stackelberg_ego_points.toFixed(2)} pts ·{" "}
                  {d().ego_driver_code} ahead{" "}
                  {(d().stackelberg_prob_ego_ahead * 100).toFixed(1)}%
                </div>
              </div>

              <div {...stylex.attrs(s.kpiBox)}>
                <div {...stylex.attrs(s.kpiLabel)}>
                  Mixed-strategy Nash equilibrium
                </div>
                <div {...stylex.attrs(s.kpiVal)}>
                  {d().ego_driver_code}{" "}
                  {d().nash_ego_expected_points.toFixed(2)} vs{" "}
                  {d().rival_driver_code}{" "}
                  {d().nash_rival_expected_points.toFixed(2)} pts
                </div>
                <div {...stylex.attrs(s.kpiHint)}>
                  Target mix:{" "}
                  {d()
                    .candidate_laps.map(
                      (l, idx) =>
                        `L${l}:${Math.round((d().nash_ego_weights[idx] ?? 0) * 100)}%`,
                    )
                    .join(" · ")}
                </div>
              </div>

              <div {...stylex.attrs(s.kpiBox)}>
                <div {...stylex.attrs(s.kpiLabel)}>
                  {d().same_team ? "Teammate split" : "Combined points peak"}
                </div>
                <div {...stylex.attrs(s.kpiVal)}>
                  L{d().cooperative_ego_lap} / L{d().cooperative_rival_lap} ·{" "}
                  {d().cooperative_combined_points.toFixed(2)} pts
                </div>
                <div {...stylex.attrs(s.kpiHint)}>
                  {d().same_team
                    ? "Avoids a double-stack stop and splits Safety Car risk"
                    : "Highest combined points if both cars cooperate"}
                </div>
              </div>
            </div>

            <div
              {...stylex.attrs(s.tableWrap)}
              tabindex="0"
              role="region"
              aria-label="Nash Payoff Matrix"
            >
              <table {...stylex.attrs(s.table)}>
                <thead>
                  <tr>
                    <th {...stylex.attrs(s.th)}>
                      {d().ego_driver_code} \ {d().rival_driver_code}
                    </th>
                    <For each={d().candidate_laps}>
                      {(rl) => <th {...stylex.attrs(s.th)}>Rival L{rl}</th>}
                    </For>
                  </tr>
                </thead>
                <tbody>
                  <For each={d().candidate_laps}>
                    {(el, i) => (
                      <tr>
                        <th {...stylex.attrs(s.th)}>
                          Ego L{el} (
                          {Math.round((d().nash_ego_weights[i()] ?? 0) * 100)}%)
                        </th>
                        <For each={d().candidate_laps}>
                          {(rl, j) => {
                            const c = cellAt(i(), j());
                            const isStack =
                              el === d().stackelberg_ego_lap &&
                              rl === d().stackelberg_rival_response_lap;
                            return (
                              <td
                                {...stylex.attrs(
                                  s.td,
                                  isStack && s.tdHighlight,
                                )}
                              >
                                <Show when={c}>
                                  {(cell) => (
                                    <div>
                                      <div {...stylex.attrs(s.cellPts)}>
                                        {cell().ego_expected_points.toFixed(1)}{" "}
                                        /{" "}
                                        {cell().rival_expected_points.toFixed(
                                          1,
                                        )}
                                      </div>
                                      <div {...stylex.attrs(s.cellMeta)}>
                                        Ahead{" "}
                                        {(cell().prob_ego_ahead * 100).toFixed(
                                          0,
                                        )}
                                        %
                                      </div>
                                    </div>
                                  )}
                                </Show>
                              </td>
                            );
                          }}
                        </For>
                      </tr>
                    )}
                  </For>
                </tbody>
              </table>
            </div>
          </>
        )}
      </Show>
    </section>
  );
}
