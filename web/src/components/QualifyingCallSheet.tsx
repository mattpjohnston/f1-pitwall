import * as stylex from "@stylexjs/stylex";
import { createMemo, For, Show } from "solid-js";
import { tokens } from "../styles/tokens.stylex";
import type { QualifyingIntelligenceBundle } from "../types";

interface QualifyingCallSheetProps {
  bundle: QualifyingIntelligenceBundle | null;
  onJumpToCorner: (sNorm: number) => void;
}

const s = stylex.create({
  strip: {
    display: "grid",
    gridTemplateColumns: "repeat(auto-fit, minmax(260px, 1fr))",
    gap: "20px",
    paddingBottom: "28px",
    borderBottomWidth: "1px",
    borderBottomStyle: "solid",
    borderBottomColor: tokens.borderSubtle,
  },
  block: {
    display: "flex",
    flexDirection: "column",
    gap: "6px",
  },
  label: {
    fontFamily: "var(--font-mono)",
    fontSize: "10.5px",
    letterSpacing: "0.06em",
    textTransform: "uppercase",
    color: tokens.textMuted,
  },
  value: {
    fontFamily: "var(--font-display)",
    fontSize: "20px",
    fontWeight: 700,
    letterSpacing: "-0.02em",
    color: tokens.textPrimary,
    fontVariantNumeric: "tabular-nums",
  },
  accentVal: {
    color: tokens.accentPapaya,
  },
  note: {
    fontSize: "13px",
    lineHeight: 1.5,
    color: tokens.textMuted,
  },
  chipRow: {
    display: "flex",
    flexWrap: "wrap",
    gap: "6px",
    marginTop: "4px",
  },
  chip: {
    padding: "5px 10px",
    borderRadius: "999px",
    borderWidth: "1px",
    borderStyle: "solid",
    borderColor: tokens.borderStrong,
    backgroundColor: "transparent",
    color: tokens.textPrimary,
    fontFamily: "var(--font-mono)",
    fontSize: "11px",
    fontWeight: 600,
    cursor: "pointer",
    fontVariantNumeric: "tabular-nums",
  },
});

export function QualifyingCallSheet(props: QualifyingCallSheetProps) {
  const topCorners = createMemo(() => {
    const corners = props.bundle?.telemetry_comparison?.corners ?? [];
    return corners
      .slice()
      .sort(
        (a, b) =>
          Math.abs(b.corner_time_delta_s) - Math.abs(a.corner_time_delta_s),
      )
      .slice(0, 3);
  });

  return (
    <Show when={props.bundle}>
      {(b) => (
        <section
          id="qualifying-call-sheet"
          {...stylex.attrs(s.strip)}
          aria-label="Qualifying call sheet"
        >
          <div {...stylex.attrs(s.block)}>
            <span {...stylex.attrs(s.label)}>
              Q3 garage release & latest safe exit
            </span>
            <span {...stylex.attrs(s.value, s.accentVal)}>
              Release at +{b().release_window.optimal_release_offset_s}s ·
              Latest{" "}
              {Math.max(
                12,
                Math.round(b().release_window.reference_lap_s + 22),
              )}
              s before chequered
            </span>
            <span {...stylex.attrs(s.note)}>
              Clean-air score{" "}
              {b().release_window.optimal_clean_air_score.toFixed(0)}/100 · S3
              traffic window{" "}
              {
                b().release_window.rival_bubbles.filter(
                  (r) => r.phase_norm >= 0.72,
                ).length
              }{" "}
              cars in final sector, for{" "}
              {b().release_window.optimal_net_delta_s >= 0 ? "+" : ""}
              {b().release_window.optimal_net_delta_s.toFixed(3)}s net gain.
            </span>
          </div>

          <div {...stylex.attrs(s.block)}>
            <span {...stylex.attrs(s.label)}>
              Track evolution and cut-off targets
            </span>
            <span {...stylex.attrs(s.value)}>
              Target{" "}
              {(
                b().cutoffs.q2_cutoff_p10_s +
                b().cutoffs.predicted_final_q3_evolution_s
              ).toFixed(3)}
              s ({b().track_evolution.slope_s_per_min >= 0 ? "+" : ""}
              {b().track_evolution.slope_s_per_min.toFixed(4)} s/min)
            </span>
            <span {...stylex.attrs(s.note)}>
              Raw P10 cut-off {b().cutoffs.q2_cutoff_p10_s.toFixed(3)}s, pole{" "}
              {b().cutoffs.pole_lap_s.toFixed(3)}s. Holdout lap RMSE{" "}
              {b().track_evolution.holdout_q3_rmse_s.toFixed(3)}s.
            </span>
          </div>

          <div {...stylex.attrs(s.block)}>
            <span {...stylex.attrs(s.label)}>Largest corner time swings</span>
            <span {...stylex.attrs(s.note)}>
              Select a corner to move the 3D position marker and 20Hz trace
              cursor.
            </span>
            <div {...stylex.attrs(s.chipRow)}>
              <For each={topCorners()}>
                {(c) => (
                  <button
                    type="button"
                    {...stylex.attrs(s.chip)}
                    onClick={() => props.onJumpToCorner(c.s_norm)}
                  >
                    Corner {c.corner_index} (
                    {c.corner_time_delta_s >= 0 ? "+" : ""}
                    {c.corner_time_delta_s.toFixed(3)}s)
                  </button>
                )}
              </For>
            </div>
          </div>
        </section>
      )}
    </Show>
  );
}
