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
    "Residual gradient-boosted trees predict the error left by the recursive Kalman filter. Delayed-feedback OnlineACI adjusts the 80% uncertainty band during rain and regulation shifts.",
  "ML-2A Pit Trigger (PM2)":
    "Out-of-fold calibrated classifier that predicts rival pit probability from tyre age, undercut gaps, teammate stops, and rejoin traffic.",
  "ML-2B Next Compound (CM1)":
    "Temperature-calibrated classifier that predicts a rival's next dry compound under the FIA two-compound rule.",
  "ML-3A Overtake Prob (OM1)":
    "Estimates per-lap overtake probability from closing rate, speed-trap delta, DRS traffic, and circuit passing history.",
  "ML-3B Traffic Delay (DM1 vs DB0)":
    "The tree model overfit dirty-air noise and raised 2026 RMSE by 0.118s. The linear dirty-air baseline DB0 stayed in production.",
  "ML-4 SC/VSC Hazard":
    "Rare crashes cause most Safety Cars without lap-time precursors. Gradient-boosted trees worsened log-loss in both unseen seasons, so the regularized circuit prior SCB1 stayed in production.",
  "Sim20 Undercut (UM2)":
    "Coupled 20-car Monte Carlo simulator scored on 2026 undercut outcomes, reaching 71.6% accuracy and a 0.207 Brier score.",
  "ML-5 Tyre Cliff Survival (CLIFF-GBDT vs DS0)":
    "Discrete-time survival model that flags a 0.65s tyre-cliff drop 3 laps ahead. It beat the logistic baseline DS0 on PR-AUC and log-loss in both 2025 and 2026.",
  "ML-6 Quantile Pace (CQR vs ML-1 OnlineACI)":
    "Quantile gradient boosting with online conformal margins cut the 80% Winkler interval score in both 2025 and 2026.",
  "ML-7 Neural Sequence Residual (MLP vs ML-1)":
    "A 64-32 ReLU neural network had higher MAE than regularized boosted trees in both 2025 and 2026 and did not ship.",
  "ML-8 Safety Car Timing (SC-HAWKES)":
    "Discrete-time self-exciting survival model that forecasts per-lap Safety Car probability, most likely lap, pack compression, and post-restart clustering. Beat constant, circuit-only, and tree baselines across 2018–2024 cross-validation as well as 2025 and 2026.",
  "Sim20 Calibrated Race Forecast (v3)":
    "Expanded 142-race simulator calibrated strictly out-of-fold on pre-2025 seasons, adding circuit overtaking elasticity, 3-state wet/dry track transitions, circuit tyre wear limits, and a 5-seed multi-car attention refiner. Beat both the previous v2 release and track-order baselines across every unseen 2025 and 2026 checkpoint.",
  "ML-7 v3 Sequence Pace (MultiScaleGRU)":
    "Multi-horizon convolutional and recurrent stint-sequence model trained on 100,301 pre-2025 laps. Lowered 5-lap pace error over the Kalman filter across CV, 2025, and 2026 for live strategy timing, while pre-2025 OOF checks kept long-horizon full-GP simulation purely on the Kalman car-pace state.",
  "Multi-Car SetTransformerV2 Blend":
    "Permutation-invariant 20-car attention refiner trained on 1,136 simulated race snapshots and blended 50/50 with the physics rollout. Cut win log-loss by ~0.20 and improved podium Brier and Top-1 accuracy across both unseen 2025 and 2026 seasons.",
  "NeuralHawkesV2 SC Timing":
    "Causal recurrent residual over the Safety Car Hawkes timing model trained across 142 pre-2025 races using strictly prior-lap features (<= lap - 1). Beat the parametric survival model on CV, 2025, and 2026 holdouts.",
  "Pre-Race Trailing Form ELO":
    "Honest negative finding: adding trailing 150-day pre-race driver and constructor grid-gain offsets improved pre-2025 CV slightly but degraded Lap-0 win log-loss in both unseen 2025 and the 2026 regulation reset. Kept disabled (0.0 weight) in production in favor of weekend Qualifying, FP2, and circuit retention priors.",
  "Sim20 Calibrated Race Forecast (v2)":
    "Previous 46-race Monte Carlo release retained in archive logs for direct v3 before/after comparison.",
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
          <h1 {...stylex.attrs(s.title)}>
            Holdout benchmarks across{" "}
            {manifest()
              ? manifest()!.n_races_train +
                manifest()!.n_races_2025 +
                manifest()!.n_races_2026
              : 92}{" "}
            Grand Prix
          </h1>
          <p {...stylex.attrs(s.lead)}>
            Pitwall trains every model on up to{" "}
            {manifest()?.n_races_train ?? 142} Grand Prix from 2018 through 2024
            (with temporal window selection locked by pre-2025
            cross-validation), then scores it on two strict unseen holdouts:{" "}
            {manifest()?.n_races_2025 ?? 24} races in 2025 and{" "}
            {manifest()?.n_races_2026 ?? 22} races after the 2026 regulation
            change. When a simpler baseline or weekend-only prior beats a
            candidate out of sample, the simpler model ships instead.
          </p>
        </header>

        <Show when={manifest()}>
          {(m) => (
            <section
              {...stylex.attrs(s.statStrip)}
              aria-label="Dataset summary"
            >
              <div {...stylex.attrs(s.statCell)}>
                <div {...stylex.attrs(s.statNum)}>{m().n_races_train}</div>
                <div {...stylex.attrs(s.statLbl)}>
                  Training races, 2018–2024
                </div>
              </div>
              <div {...stylex.attrs(s.statCell)}>
                <div {...stylex.attrs(s.statNum)}>{m().n_races_2025}</div>
                <div {...stylex.attrs(s.statLbl)}>2025 holdout races</div>
              </div>
              <div {...stylex.attrs(s.statCell)}>
                <div {...stylex.attrs(s.statNum)}>{m().n_races_2026}</div>
                <div {...stylex.attrs(s.statLbl)}>
                  2026 regulation-shift races
                </div>
              </div>
              <div {...stylex.attrs(s.statCell)}>
                <div {...stylex.attrs(s.statNum)}>
                  {promoted().length} / {rejected().length}
                </div>
                <div {...stylex.attrs(s.statLbl)}>Promoted vs rejected</div>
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
                    <span
                      {...stylex.attrs(
                        row.verdict === "PASSED" ? s.badgePass : s.badgeCond,
                      )}
                    >
                      {row.verdict}
                    </span>
                  </div>
                  <div>
                    <h3 {...stylex.attrs(s.modelName)}>{row.model_id}</h3>
                    <p {...stylex.attrs(s.modelNote)}>
                      {MODEL_NOTES[row.model_id] ?? row.task}
                    </p>
                  </div>
                  <div {...stylex.attrs(s.metricsCol)}>
                    <div>
                      <span style={{ color: "#9298a6" }}>2025:</span>{" "}
                      {row.split_2025}
                    </div>
                    <div>
                      <span style={{ color: "#9298a6" }}>2026:</span>{" "}
                      {row.split_2026}
                    </div>
                  </div>
                </article>
              )}
            </For>
          </div>
        </section>

        <section>
          <h2 {...stylex.attrs(s.sectionTitle)}>
            Rejected models where statistical baselines won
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
                    <p {...stylex.attrs(s.modelNote)}>
                      {MODEL_NOTES[row.model_id] ?? row.task}
                    </p>
                  </div>
                  <div {...stylex.attrs(s.metricsCol)}>
                    <div>
                      <span style={{ color: "#9298a6" }}>2025:</span>{" "}
                      {row.split_2025}
                    </div>
                    <div>
                      <span style={{ color: "#9298a6" }}>2026:</span>{" "}
                      {row.split_2026}
                    </div>
                  </div>
                </article>
              )}
            </For>
          </div>
        </section>

        <Link to="/learn" {...stylex.attrs(s.linkBtn)}>
          Read the first-principles guide
        </Link>
      </main>
    </div>
  );
}
