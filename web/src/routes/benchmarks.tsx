import * as stylex from "@stylexjs/stylex";
import { createFileRoute, Link } from "@tanstack/solid-router";
import { createMemo, For, onSettled, Show } from "solid-js";
import { AppShellNav } from "../components/AppShellNav";
import { ensurePitWallData, manifest } from "../lib/pitwallStore";
import { isLightTheme } from "../lib/theme";
import { lightTheme, tokens } from "../styles/tokens.stylex";

export const Route = createFileRoute("/benchmarks")({
  component: () => <BenchmarksPage />,
});

const MODEL_NOTES: Record<string, string> = {
  "ML-1 Pace + ACI":
    "Residual gradient-boosted trees predict what the recursive Kalman filter misses, while delayed-feedback OnlineACI dynamically scales uncertainty bands for rain and regulation resets.",
  "ML-2A Pit Trigger (PM2)":
    "Calibrated out-of-fold classifier modeling rival pit likelihood from tyre age, undercut gaps, teammate stops, and rejoin traffic density.",
  "ML-2B Next Compound (CM1)":
    "Temperature-calibrated multiclass selector predicting rival compound choice under FIA dry two-compound regulations.",
  "ML-3A Overtake Prob (OM1)":
    "Per-lap passing odds conditioned on closing rate, speed-trap delta, DRS train blocking, and circuit overtaking history.",
  "ML-3B Traffic Delay (DM1 vs DB0)":
    "Tree model overfit dirty-air blocking noise and degraded 2026 RMSE by +0.118s; the simpler linear dirty-air baseline (DB0) beat ML cleanly and stayed in production.",
  "ML-4 SC/VSC Hazard":
    "Safety Cars are driven by rare, unpredictable incidents. Gradient-boosted trees worsened log-loss in both unseen seasons, so the regularized circuit hazard prior (SCB1) stayed promoted.",
  "Sim20 Undercut (UM2)":
    "Coupled 20-car Monte Carlo race engine evaluated on 2026 undercut outcomes (71.6% accuracy, Brier 0.207).",
  "ML-5 Tyre Cliff Survival (CLIFF-GBDT vs DS0)":
    "Discrete-time person-lap survival model detecting +0.65s thermal/wear cliffs 3 laps ahead. Beat logistic survival DS0 on both unseen 2025 and 2026 PR-AUC and LogLoss.",
  "ML-6 Quantile Pace (CQR vs ML-1 OnlineACI)":
    "Quantile gradient boosting paired with online conformal margins sharpened 80% Winkler interval width across both 2025 and the 2026 regulation shift.",
  "ML-7 Neural Sequence Residual (MLP vs ML-1)":
    "A 64-32 ReLU neural network trailed regularized boosted trees on tabular causal telemetry in both unseen seasons and remains honestly rejected.",
};

const s = stylex.create({
  page: {
    minHeight: "100vh",
    backgroundColor: tokens.bgCanvas,
    color: tokens.textPrimary,
  },
  main: {
    maxWidth: "1280px",
    margin: "0 auto",
    padding: "64px 28px 96px",
    display: "flex",
    flexDirection: "column",
    gap: "52px",
    "@media (max-width: 720px)": {
      padding: "36px 14px 72px",
      gap: "36px",
    },
  },
  hero: {
    display: "flex",
    flexDirection: "column",
    gap: "18px",
    paddingBottom: "36px",
    borderBottomWidth: "1px",
    borderBottomStyle: "solid",
    borderBottomColor: tokens.borderSubtle,
  },
  title: {
    margin: 0,
    fontFamily: "var(--font-display)",
    fontSize: "clamp(2.2rem, 4.4vw, 3.6rem)",
    fontWeight: 700,
    letterSpacing: "-0.04em",
    lineHeight: 1.02,
    maxWidth: "22ch",
  },
  lead: {
    margin: 0,
    fontSize: "16.5px",
    lineHeight: 1.65,
    color: tokens.textMuted,
    maxWidth: "66ch",
  },
  statStrip: {
    display: "grid",
    gridTemplateColumns: "repeat(4, minmax(0, 1fr))",
    borderTopWidth: "1px",
    borderTopStyle: "solid",
    borderTopColor: tokens.borderSubtle,
    borderBottomWidth: "1px",
    borderBottomStyle: "solid",
    borderBottomColor: tokens.borderSubtle,
    "@media (max-width: 780px)": {
      gridTemplateColumns: "repeat(2, minmax(0, 1fr))",
    },
  },
  statCell: {
    padding: "24px 20px",
    borderRightWidth: "1px",
    borderRightStyle: "solid",
    borderRightColor: tokens.borderSubtle,
  },
  statNum: {
    fontFamily: "var(--font-display)",
    fontSize: "clamp(1.8rem, 3vw, 2.6rem)",
    fontWeight: 700,
    letterSpacing: "-0.03em",
    color: tokens.textPrimary,
  },
  statLbl: {
    marginTop: "6px",
    fontSize: "13px",
    color: tokens.textMuted,
  },
  sectionTitle: {
    margin: "0 0 18px",
    fontFamily: "var(--font-display)",
    fontSize: "24px",
    fontWeight: 700,
    letterSpacing: "-0.025em",
  },
  rowList: {
    display: "flex",
    flexDirection: "column",
    borderTopWidth: "1px",
    borderTopStyle: "solid",
    borderTopColor: tokens.borderSubtle,
  },
  gateRow: {
    display: "grid",
    gridTemplateColumns: "150px 1.2fr 1.3fr",
    gap: "24px",
    padding: "22px 0",
    borderBottomWidth: "1px",
    borderBottomStyle: "solid",
    borderBottomColor: tokens.borderSubtle,
    alignItems: "start",
    "@media (max-width: 900px)": {
      gridTemplateColumns: "1fr",
      gap: "10px",
    },
  },
  badgePass: {
    display: "inline-block",
    padding: "4px 10px",
    borderRadius: "999px",
    backgroundColor: "rgba(0, 208, 132, 0.14)",
    color: tokens.accentGreen,
    fontFamily: "var(--font-mono)",
    fontSize: "11px",
    fontWeight: 700,
  },
  badgeReject: {
    display: "inline-block",
    padding: "4px 10px",
    borderRadius: "999px",
    backgroundColor: "rgba(255, 46, 76, 0.14)",
    color: tokens.accentRed,
    fontFamily: "var(--font-mono)",
    fontSize: "11px",
    fontWeight: 700,
  },
  badgeCond: {
    display: "inline-block",
    padding: "4px 10px",
    borderRadius: "999px",
    backgroundColor: "rgba(245, 166, 35, 0.14)",
    color: tokens.accentAmber,
    fontFamily: "var(--font-mono)",
    fontSize: "11px",
    fontWeight: 700,
  },
  modelName: {
    margin: 0,
    fontFamily: "var(--font-display)",
    fontSize: "18px",
    fontWeight: 700,
    letterSpacing: "-0.015em",
  },
  modelNote: {
    margin: "6px 0 0",
    fontSize: "13.5px",
    lineHeight: 1.58,
    color: tokens.textMuted,
  },
  metricsCol: {
    fontFamily: "var(--font-mono)",
    fontSize: "12px",
    lineHeight: 1.75,
    color: tokens.textPrimary,
    fontVariantNumeric: "tabular-nums",
  },
  linkBtn: {
    alignSelf: "flex-start",
    padding: "10px 18px",
    borderRadius: "999px",
    backgroundColor: tokens.accentPapaya,
    color: "#ffffff",
    fontSize: "13.5px",
    fontWeight: 600,
    textDecoration: "none",
  },
});

function BenchmarksPage() {
  onSettled(() => {
    void ensurePitWallData();
  });

  const promoted = createMemo(() =>
    (manifest()?.models ?? []).filter((m) => m.verdict !== "NEGATIVE_REJECTED"),
  );
  const rejected = createMemo(() =>
    (manifest()?.models ?? []).filter((m) => m.verdict === "NEGATIVE_REJECTED"),
  );

  return (
    <div {...stylex.attrs(s.page, isLightTheme() && lightTheme)}>
      <AppShellNav activeRoute="benchmarks" />

      <main {...stylex.attrs(s.main)}>
        <header {...stylex.attrs(s.hero)}>
          <h1 {...stylex.attrs(s.title)}>86 Grand Prix. Zero look-ahead. Honest holdout gates.</h1>
          <p {...stylex.attrs(s.lead)}>
            Every model on APEX is trained strictly on 2023–2024 seasons and judged on two future
            holdout seasons it never saw: 24 races from 2025 and 22 races across the 2026 regulation
            shift. Where a simpler statistical baseline wins out of sample, the machine learning
            model stays rejected.
          </p>
        </header>

        <Show when={manifest()}>
          {(m) => (
            <section {...stylex.attrs(s.statStrip)} aria-label="Dataset summary">
              <div {...stylex.attrs(s.statCell)}>
                <div {...stylex.attrs(s.statNum)}>{m().n_races_train}</div>
                <div {...stylex.attrs(s.statLbl)}>Training races (2023–2024)</div>
              </div>
              <div {...stylex.attrs(s.statCell)}>
                <div {...stylex.attrs(s.statNum)}>{m().n_races_2025}</div>
                <div {...stylex.attrs(s.statLbl)}>Unseen holdout races (2025)</div>
              </div>
              <div {...stylex.attrs(s.statCell)}>
                <div {...stylex.attrs(s.statNum)}>{m().n_races_2026}</div>
                <div {...stylex.attrs(s.statLbl)}>Regulation-shift races (2026)</div>
              </div>
              <div {...stylex.attrs(s.statCell)}>
                <div {...stylex.attrs(s.statNum)}>
                  {promoted().length} / {rejected().length}
                </div>
                <div {...stylex.attrs(s.statLbl)}>Promoted vs honestly rejected</div>
              </div>
            </section>
          )}
        </Show>

        <section>
          <h2 {...stylex.attrs(s.sectionTitle)}>Promoted production models</h2>
          <div {...stylex.attrs(s.rowList)}>
            <For each={promoted()}>
              {(row) => (
                <article {...stylex.attrs(s.gateRow)}>
                  <div>
                    <span {...stylex.attrs(row.verdict === "PASSED" ? s.badgePass : s.badgeCond)}>
                      {row.verdict}
                    </span>
                  </div>
                  <div>
                    <h3 {...stylex.attrs(s.modelName)}>{row.model_id}</h3>
                    <p {...stylex.attrs(s.modelNote)}>{MODEL_NOTES[row.model_id] ?? row.task}</p>
                  </div>
                  <div {...stylex.attrs(s.metricsCol)}>
                    <div>
                      <span style={{ color: "#9298a6" }}>2025:</span> {row.split_2025}
                    </div>
                    <div>
                      <span style={{ color: "#9298a6" }}>2026:</span> {row.split_2026}
                    </div>
                  </div>
                </article>
              )}
            </For>
          </div>
        </section>

        <section>
          <h2 {...stylex.attrs(s.sectionTitle)}>
            Honestly rejected out of sample (classical DS baselines kept)
          </h2>
          <div {...stylex.attrs(s.rowList)}>
            <For each={rejected()}>
              {(row) => (
                <article {...stylex.attrs(s.gateRow)}>
                  <div>
                    <span {...stylex.attrs(s.badgeReject)}>{row.verdict}</span>
                  </div>
                  <div>
                    <h3 {...stylex.attrs(s.modelName)}>{row.model_id}</h3>
                    <p {...stylex.attrs(s.modelNote)}>{MODEL_NOTES[row.model_id] ?? row.task}</p>
                  </div>
                  <div {...stylex.attrs(s.metricsCol)}>
                    <div>
                      <span style={{ color: "#9298a6" }}>2025:</span> {row.split_2025}
                    </div>
                    <div>
                      <span style={{ color: "#9298a6" }}>2026:</span> {row.split_2026}
                    </div>
                  </div>
                </article>
              )}
            </For>
          </div>
        </section>

        <Link to="/learn" {...stylex.attrs(s.linkBtn)}>
          Understand every model from first principles →
        </Link>
      </main>
    </div>
  );
}
