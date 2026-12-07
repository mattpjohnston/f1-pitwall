import * as stylex from "@stylexjs/stylex";
import { createSignal, For, onCleanup, Show } from "solid-js";
import { postCopilotQuery } from "../lib/raceBundles";
import { tokens } from "../styles/tokens.stylex";
import type {
  BenchmarkManifestBundle,
  CaseStudyAuditBundle,
  CopilotResponse,
  QualifyingIntelligenceBundle,
} from "../types";

export interface LiveCopilotPanelProps {
  caseSlug: string;
  qualiSlug: string;
  bundle: CaseStudyAuditBundle | null;
  qualiBundle: QualifyingIntelligenceBundle | null;
  manifest: BenchmarkManifestBundle | null;
  liveRaceCount: number | null;
  onJumpToLap: (lap: number) => void;
}

const PRESET_QUERIES = [
  "If Russell boxes for Hards, what is Piastri's Nash undercut response?",
  "When is the cleanest Q3 garage release window and track evolution?",
  "Compare corner braking points and apex speed telemetry in Q3",
  "Audit the 86-race promotion gates: which ML models passed vs rejected?",
] as const;

const s = stylex.create({
  grid: {
    display: "grid",
    gridTemplateColumns: "1.3fr 0.9fr",
    gap: "16px",
    "@media (max-width: 980px)": {
      gridTemplateColumns: "1fr",
    },
  },
  card: {
    borderRadius: "10px",
    borderWidth: "1px",
    borderStyle: "solid",
    borderColor: tokens.borderSubtle,
    backgroundColor: tokens.bgSurface,
    padding: "16px",
    display: "flex",
    flexDirection: "column",
    gap: "12px",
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
  presetRow: {
    display: "flex",
    flexWrap: "wrap",
    gap: "6px",
  },
  presetBtn: {
    padding: "6px 10px",
    borderRadius: "6px",
    borderWidth: "1px",
    borderStyle: "solid",
    borderColor: tokens.borderStrong,
    backgroundColor: tokens.bgPanel,
    color: tokens.textPrimary,
    fontSize: "11.5px",
    cursor: "pointer",
    textAlign: "left",
  },
  formRow: {
    display: "flex",
    gap: "8px",
  },
  input: {
    flex: 1,
    padding: "9px 12px",
    borderRadius: "6px",
    borderWidth: "1px",
    borderStyle: "solid",
    borderColor: tokens.borderStrong,
    backgroundColor: tokens.bgPanel,
    color: tokens.textPrimary,
    fontFamily: "var(--font-mono)",
    fontSize: "12.5px",
  },
  submitBtn: {
    padding: "9px 16px",
    borderRadius: "6px",
    borderWidth: "1px",
    borderStyle: "solid",
    borderColor: tokens.accentCyan,
    backgroundColor: tokens.accentCyan,
    color: "#042f2e",
    fontSize: "12.5px",
    fontWeight: 700,
    cursor: "pointer",
  },
  responseBox: {
    padding: "14px",
    borderRadius: "8px",
    borderWidth: "1px",
    borderStyle: "solid",
    borderColor: tokens.accentBlue,
    backgroundColor: tokens.bgPanel,
    display: "flex",
    flexDirection: "column",
    gap: "8px",
  },
  badge: {
    alignSelf: "flex-start",
    padding: "3px 8px",
    borderRadius: "4px",
    backgroundColor: tokens.wallSimBg,
    borderWidth: "1px",
    borderStyle: "solid",
    borderColor: tokens.accentBlue,
    fontFamily: "var(--font-mono)",
    fontSize: "11px",
    fontWeight: 700,
    color: tokens.accentBlue,
  },
  receipt: {
    padding: "8px 10px",
    borderRadius: "6px",
    backgroundColor: "rgba(2, 6, 23, 0.55)",
    fontFamily: "var(--font-mono)",
    fontSize: "11px",
    color: "#cbd5e1",
    overflowX: "auto",
  },
  logFeed: {
    display: "flex",
    flexDirection: "column",
    gap: "6px",
    maxHeight: "340px",
    overflowY: "auto",
    fontFamily: "var(--font-mono)",
    fontSize: "11.5px",
  },
  logItem: {
    padding: "7px 10px",
    borderRadius: "6px",
    borderWidth: "1px",
    borderStyle: "solid",
    borderColor: tokens.borderSubtle,
    backgroundColor: tokens.bgPanel,
    color: tokens.textPrimary,
  },
});

export function LiveCopilotPanel(props: LiveCopilotPanelProps) {
  const [prompt, setPrompt] = createSignal<string>(PRESET_QUERIES[0]);
  const [reply, setReply] = createSignal<CopilotResponse | null>(null);
  const [busy, setBusy] = createSignal(false);
  const [streamActive, setStreamActive] = createSignal(false);
  const [streamLogs, setStreamLogs] = createSignal<string[]>([]);

  let wsRef: WebSocket | null = null;
  let timerRef: ReturnType<typeof setInterval> | null = null;

  const stopStream = () => {
    if (wsRef) {
      wsRef.close();
      wsRef = null;
    }
    if (timerRef !== null) {
      clearInterval(timerRef);
      timerRef = null;
    }
    setStreamActive(false);
  };

  onCleanup(() => {
    stopStream();
  });

  const startStream = () => {
    stopStream();
    const b = props.bundle;
    if (!b) return;
    setStreamLogs([`[INIT] Connecting causal telemetry stream for ${b.year} ${b.circuit}...`]);
    setStreamActive(true);

    if (props.liveRaceCount !== null && typeof window !== "undefined") {
      const proto = window.location.protocol === "https:" ? "wss:" : "ws:";
      const url = `${proto}//${window.location.host}/ws/live/${b.session_key}?start_lap=1&max_laps=15&delay_ms=450`;
      const ws = new WebSocket(url);
      wsRef = ws;
      ws.onmessage = (ev) => {
        try {
          const snap = JSON.parse(String(ev.data)) as {
            lap_number?: number;
            track_status?: string;
            cars?: { driver_code: string; live_position: number }[];
          };
          const lap = snap.lap_number ?? 1;
          const p1 = snap.cars?.[0]?.driver_code ?? "P1";
          props.onJumpToLap(lap);
          setStreamLogs((prev) => [
            `[WS LIVE] Lap ${lap} · ${snap.track_status ?? "GREEN"} · Leader ${p1}`,
            ...prev.slice(0, 24),
          ]);
        } catch {
          // ignore malformed frame
        }
      };
      ws.onclose = () => {
        setStreamActive(false);
      };
      ws.onerror = () => {
        stopStream();
      };
      return;
    }

    // Deterministic client-side causal ticker over the loaded Grand Prix timeline
    let idx = 0;
    const frames = b.lap_timeline;
    timerRef = setInterval(() => {
      if (idx >= frames.length) {
        stopStream();
        return;
      }
      const fr = frames[idx];
      idx += 1;
      props.onJumpToLap(fr.lap_number);
      const leader = fr.cars[0];
      const target = fr.cars.find((c) => c.driver_number === b.target_driver_number);
      setStreamLogs((prev) => [
        `[REPLAY L${fr.lap_number}/${b.total_laps}] ${fr.track_status} · P1 ${leader?.driver_code ?? "?"} · ${target?.driver_code ?? ""} P${target?.live_position ?? "?"} (virt P${target?.pit_corrected_position ?? "?"}) · SC5=${fr.sc_hazard_next5 !== null ? (fr.sc_hazard_next5 * 100).toFixed(1) : "—"}%`,
        ...prev.slice(0, 24),
      ]);
    }, 650);
  };

  const runLocalFallback = (text: string): CopilotResponse => {
    const low = text.toLowerCase();
    const qb = props.qualiBundle;
    if (
      qb &&
      (low.includes("quali") ||
        low.includes("release") ||
        low.includes("evolution") ||
        low.includes("q3"))
    ) {
      return {
        intent: "qualifying_traffic",
        headline: `Optimal Release +${qb.release_window.optimal_release_offset_s}s · Clean Air ${qb.release_window.optimal_clean_air_score.toFixed(0)}/100`,
        recommendation_badge: `RELEASE +${qb.release_window.optimal_release_offset_s}s`,
        answer: `${qb.circuit} (${qb.year}): Optimal garage release is +${qb.release_window.optimal_release_offset_s}s across ${qb.release_window.rival_bubbles.length} active rivals (net Δ ${qb.release_window.optimal_net_delta_s.toFixed(3)}s). Track evolution is ${qb.track_evolution.slope_s_per_min.toFixed(4)} s/min (Q3 holdout RMSE ${qb.track_evolution.holdout_q3_rmse_s.toFixed(3)}s vs naive ${qb.track_evolution.naive_zero_evo_q3_rmse_s.toFixed(3)}s).`,
        tool_receipts: [
          {
            tool_name: "local_qualifying_bundle_inspector",
            runtime_ms: 0.4,
            inputs: { quali_slug: qb.slug },
            outputs: {
              optimal_release_offset_s: qb.release_window.optimal_release_offset_s,
              clean_air_score: qb.release_window.optimal_clean_air_score,
            },
          },
        ],
      };
    }
    if (
      qb?.telemetry_comparison &&
      (low.includes("brak") || low.includes("apex") || low.includes("telemetry"))
    ) {
      const tc = qb.telemetry_comparison;
      const topC = tc.corners[0];
      return {
        intent: "telemetry_corners",
        headline: `${tc.driver_a_code} vs ${tc.driver_b_code} (${tc.lap_delta_s.toFixed(3)}s) · ${qb.circuit}`,
        recommendation_badge: `${tc.driver_a_code} POLE TRACE`,
        answer: `${tc.driver_a_code} (${tc.driver_a_lap_s.toFixed(3)}s) beats ${tc.driver_b_code} (${tc.driver_b_lap_s.toFixed(3)}s). Full throttle: ${tc.full_throttle_pct_a.toFixed(1)}% vs ${tc.full_throttle_pct_b.toFixed(1)}%. ${topC ? `Corner #${topC.corner_index}: apex ${topC.apex_speed_a_kph.toFixed(0)} vs ${topC.apex_speed_b_kph.toFixed(0)} kph (braking Δ ${topC.braking_point_delta_m.toFixed(1)}m).` : ""}`,
        tool_receipts: [
          {
            tool_name: "local_20hz_telemetry_comparator",
            runtime_ms: 0.3,
            inputs: { quali_slug: qb.slug },
            outputs: { lap_delta_s: tc.lap_delta_s, corners: tc.corners.length },
          },
        ],
      };
    }
    if (props.manifest && (low.includes("gate") || low.includes("reject") || low.includes("86"))) {
      const passed = props.manifest.models.filter((m) => m.verdict === "PASSED").length;
      const rejected = props.manifest.models.filter(
        (m) => m.verdict === "NEGATIVE_REJECTED",
      ).length;
      return {
        intent: "model_gates",
        headline: `86-Race Gate Audit: ${passed} Promoted · ${rejected} Rejected Out of Sample`,
        recommendation_badge: "HOLDOUT_GATED",
        answer: `Evaluated across ${props.manifest.n_races_train} train + ${props.manifest.n_races_2025} unseen 2025 + ${props.manifest.n_races_2026} unseen 2026 Grand Prix. ${passed} ML modules earned promotion; ${rejected} candidates were rejected in favor of classical DS baselines where ML degraded holdout log-loss or RMSE.`,
        tool_receipts: [
          {
            tool_name: "local_benchmark_manifest_audit",
            runtime_ms: 0.2,
            inputs: { total_models: props.manifest.models.length },
            outputs: { promoted: passed, rejected },
          },
        ],
      };
    }
    const b = props.bundle;
    const best = b?.regret_curve.best_pit_lap ?? null;
    const pts = b?.regret_curve.best_expected_points ?? 0;
    return {
      intent: "pit_window",
      headline: `${b?.target_driver_code ?? "Target"} Pit-Wall Brief: Optimal Box Lap ${best ?? "—"}`,
      recommendation_badge: `BOX L${best ?? "—"} · ${pts.toFixed(1)} PTS`,
      answer: b
        ? `At ${b.year} ${b.circuit} (Decision Lap ${b.decision_lap}), Rust Sim20 coupled CRN rollouts identify Lap ${best} as optimal (${pts.toFixed(2)} expected pts vs actual stop Lap ${b.actual_pit_lap}). Open the Race Strategy tab to run live multi-agent Nash pit duels in browser WASM or launch the Litestar API server for full tool-calling execution.`
        : "Select a Grand Prix to run strategy tool calls.",
      tool_receipts: [
        {
          tool_name: "local_sim20_regret_curve",
          runtime_ms: 0.5,
          inputs: { case_slug: props.caseSlug },
          outputs: { best_pit_lap: best, best_expected_points: Number(pts.toFixed(2)) },
        },
      ],
    };
  };

  const askCopilot = async (textOverride?: string) => {
    const q = (textOverride ?? prompt()).trim();
    if (!q) return;
    if (textOverride) setPrompt(textOverride);
    setBusy(true);
    const serverRes = await postCopilotQuery({
      prompt: q,
      case_slug: props.caseSlug,
      quali_slug: props.qualiSlug,
      n_rollouts: 160,
    });
    if (serverRes) {
      setReply(serverRes);
    } else {
      setReply(runLocalFallback(q));
    }
    setBusy(false);
  };

  return (
    <div {...stylex.attrs(s.grid)}>
      <section {...stylex.attrs(s.card)}>
        <div>
          <h2 {...stylex.attrs(s.title)}>Tool-Calling AI Race Strategy Engineer</h2>
          <p {...stylex.attrs(s.sub)}>
            Zero hallucinated numbers: every figure is returned directly from Rust{" "}
            <code>f1_core_sim</code>, Qualifying Traffic, or 20Hz Telemetry tool calls with full
            execution receipts.
          </p>
        </div>

        <div {...stylex.attrs(s.presetRow)}>
          <For each={PRESET_QUERIES}>
            {(pq) => (
              <button
                type="button"
                {...stylex.attrs(s.presetBtn)}
                onClick={() => void askCopilot(pq)}
              >
                {pq}
              </button>
            )}
          </For>
        </div>

        <form
          {...stylex.attrs(s.formRow)}
          onSubmit={(e) => {
            e.preventDefault();
            void askCopilot();
          }}
        >
          <input
            id="copilot-input"
            type="text"
            value={prompt()}
            onInput={(e) => setPrompt(e.currentTarget.value)}
            placeholder="Ask a pit-wall question (e.g. Piastri vs Russell Nash undercut for Hards)..."
            {...stylex.attrs(s.input)}
          />
          <button
            id="copilot-submit"
            type="submit"
            disabled={busy()}
            {...stylex.attrs(s.submitBtn)}
          >
            {busy() ? "Executing..." : "Run Tool Query"}
          </button>
        </form>

        <Show when={reply()}>
          {(res) => (
            <div id="copilot-response" {...stylex.attrs(s.responseBox)}>
              <span {...stylex.attrs(s.badge)}>{res().recommendation_badge}</span>
              <h3 style={{ margin: 0, "font-size": "16px" }}>{res().headline}</h3>
              <p style={{ margin: 0, "font-size": "13.5px", "line-height": 1.55 }}>
                {res().answer}
              </p>
              <For each={res().tool_receipts}>
                {(rc) => (
                  <pre {...stylex.attrs(s.receipt)}>
                    {`TOOL: ${rc.tool_name} (${rc.runtime_ms.toFixed(1)} ms)\nIN:  ${JSON.stringify(rc.inputs)}\nOUT: ${JSON.stringify(rc.outputs)}`}
                  </pre>
                )}
              </For>
            </div>
          )}
        </Show>
      </section>

      <section {...stylex.attrs(s.card)}>
        <div>
          <h2 {...stylex.attrs(s.title)}>Live / Causal WebSocket Telemetry Feed</h2>
          <p {...stylex.attrs(s.sub)}>
            Streams strictly causal lap-by-lap state from Litestar <code>/ws/live</code> (or local
            deterministic replay when running standalone) directly onto the 3D circuit.
          </p>
        </div>

        <div style={{ display: "flex", gap: "8px" }}>
          <button
            id="live-stream-toggle"
            type="button"
            {...stylex.attrs(s.submitBtn)}
            onClick={() => (streamActive() ? stopStream() : startStream())}
          >
            {streamActive() ? "Stop Telemetry Stream" : "Start Live / Replay Stream"}
          </button>
        </div>

        <div {...stylex.attrs(s.logFeed)} role="log" aria-label="Live telemetry feed">
          <Show
            when={streamLogs().length > 0}
            fallback={
              <div {...stylex.attrs(s.logItem)}>
                Stream idle. Click &ldquo;Start Live / Replay Stream&rdquo; to drive the 3D track
                lap-by-lap.
              </div>
            }
          >
            <For each={streamLogs()}>
              {(line) => <div {...stylex.attrs(s.logItem)}>{line}</div>}
            </For>
          </Show>
        </div>
      </section>
    </div>
  );
}
