import * as stylex from "@stylexjs/stylex";
import { createEffect, createMemo, createSignal, For, Show } from "solid-js";
import {
  computeTyreCliffSurvival,
  evaluateTrafficGapWindow,
  fitSignalRegression,
  runOnlineKalman2State,
  simulateOnlineAciReplay,
  solveInteractiveNash2x2,
  type SignalPoint,
} from "../lib/companionMath";
import { tokens } from "../styles/tokens.stylex";
import type {
  BenchmarkManifestBundle,
  CaseStudyAuditBundle,
  QualifyingIntelligenceBundle,
} from "../types";

export type CompanionTopicId =
  | "signal-causality"
  | "kalman-state"
  | "conformal-pace"
  | "survival-cliff"
  | "game-theory-crn"
  | "quali-econometrics";

export interface FirstPrinciplesCompanionProps {
  activeTopic: CompanionTopicId;
  onSelectTopic: (topic: CompanionTopicId) => void;
  bundle: CaseStudyAuditBundle | null;
  qualiBundle: QualifyingIntelligenceBundle | null;
  manifest: BenchmarkManifestBundle | null;
}

interface ChapterStep {
  heading: string;
  body: string;
}

interface ChapterEssay {
  id: CompanionTopicId;
  num: string;
  shortTitle: string;
  title: string;
  subtitle: string;
  puzzle: string;
  steps: readonly ChapterStep[];
  equationTitle: string;
  equationLines: string;
  symbolLegend: readonly { sym: string; meaning: string }[];
  verdict: string;
}

const CHAPTERS: readonly ChapterEssay[] = [
  {
    id: "signal-causality",
    num: "01",
    shortTitle: "Decomposing lap times",
    title: "Separating fuel burn, outliers, and tyre wear",
    subtitle:
      "Every raw lap time mixes four physical effects that you must separate before fitting a pace model.",
    puzzle:
      "During Stint 1 in Bahrain, Oscar Piastri runs a 1:37.9 on Lap 3. Ten laps later, on older tyres, he runs a 1:37.4. Fit a linear regression to those raw times and the slope says tyres get faster as they wear.",
    steps: [
      {
        heading: "1. Fuel burn cancels tyre wear in raw times",
        body: "An F1 car starts with about 100 kg of fuel and burns 1.7 kg per lap. Less mass improves acceleration and braking under F = ma, cutting lap time by about 0.06 seconds per lap. Tyre degradation slows the car in the opposite direction. Because the stopwatch records only their sum, fuel burn offsets wear in the raw trend.",
      },
      {
        heading: "2. Outliers skew squared-error fits",
        body: "Ordinary least squares minimizes squared residuals. One Safety Car lap that is 30 seconds slow adds 900 to the squared error, pulling the fitted line away from green-flag pace. Removing neutralized and pit laps first, then filtering remaining spikes with Median Absolute Deviation, keeps lockups from distorting the wear slope.",
      },
      {
        heading: "3. Causal features use only completed laps",
        body: "Public stint tables include a lap_end column showing when a driver later pitted. Training a live model on stint length or stint averages leaks future information. On Lap 11, no team knows whether a car will pit on Lap 14 or Lap 26. Pitwall computes every feature forward using only laps with finish_ts at or before the current lap.",
      },
    ],
    equationTitle: "Additive physical pace model",
    equationLines:
      "y_raw(t)   = alpha_car + beta_wear * age(t) - 0.06 * lap(t) + wake(gap) + eps(t)\ny_clean(t) = y_raw(t)  + 0.06 * (lap(t) - lap_ref)   [filtered to green, non-pit laps]",
    symbolLegend: [
      {
        sym: "alpha_car",
        meaning: "Fresh-tyre baseline pace of car and driver on that compound.",
      },
      {
        sym: "beta_wear",
        meaning:
          "Tyre degradation slope in seconds lost per lap of rubber age.",
      },
      {
        sym: "-0.06 * lap(t)",
        meaning: "Fuel mass burn gain from F = ma, about 0.06 s/lap.",
      },
      {
        sym: "wake(gap)",
        meaning: "Downforce loss when following within 1.6s of a rival.",
      },
    ],
    verdict:
      "Subtract known physics before fitting a statistical model. Removing the 0.06 s/lap fuel term prevents negative wear slopes and reduces estimation variance on new circuits.",
  },
  {
    id: "kalman-state",
    num: "02",
    shortTitle: "Kalman filtering",
    title: "Estimating tyre wear on Lap 4 with a two-state Kalman filter",
    subtitle:
      "Why three-lap regressions swing wildly early in a stint, and how a recursive Kalman filter stabilizes pace and wear estimates.",
    puzzle:
      "A driver pits for Hard tyres on Lap 15. By Lap 18, you have three clean laps. If a headwind gust costs 0.4 seconds on Lap 18, a three-point regression estimates 0.20 seconds per lap of wear and triggers an early second stop.",
    steps: [
      {
        heading: "1. Start from a compound prior",
        body: "Before Lap 15 starts, practice runs and earlier stints show that Hard tyres in Bahrain degrade at about 0.045 s/lap, with 0.02 s/lap standard deviation. Setting a Bayesian prior from compound and teammate history keeps one noisy lap on Lap 16 from swinging the slope.",
      },
      {
        heading: "2. Kalman gain weights prior against new laps",
        body: "After each clean lap, the filter computes the innovation, which is observed lap time minus predicted lap time. It scales that error by the Kalman gain K. When observation noise R is high in wind or traffic, K stays small and limits the update. When prior uncertainty P is high early in a stint, K is larger and the estimate shifts faster.",
      },
      {
        heading: "3. Exponential forgetting tracks changing grip",
        body: "Track rubber builds up, clouds can cool asphalt by 8°C, and new 2026 circuits such as Madring have no prior race history. Dividing prior covariance P by lambda = 0.95 on each lap down-weights older laps so the M1-v2 filter adapts to grip shifts without resetting.",
      },
    ],
    equationTitle: "Two-state recursive Kalman update",
    equationLines:
      "State:    x_t       = [ pace_level_t,  deg_slope_t ]^T\nPredict:  P_(t|t-1) = (F P_(t-1) F^T) / lambda + Q\nGain:     K_t       = P_(t|t-1) H^T / (H P_(t|t-1) H^T + R)\nUpdate:   x_t       = x_(t|t-1) + K_t * (y_t - H x_(t|t-1))",
    symbolLegend: [
      {
        sym: "x_t",
        meaning:
          "Hidden 2D state holding car baseline pace and degradation slope in s/lap.",
      },
      {
        sym: "R",
        meaning:
          "Lap-to-lap observation noise variance, higher during traffic or wind.",
      },
      {
        sym: "Q",
        meaning: "Process drift allowing pace to wander over a stint.",
      },
      {
        sym: "lambda",
        meaning:
          "Forgetting factor at 0.95 so the filter adapts on new 2026 tracks.",
      },
    ],
    verdict:
      "M1-v2 produces a live posterior mean and covariance matrix for all 20 cars by Lap 3. The 20-car Monte Carlo simulator samples lap-time uncertainty from that covariance.",
  },
  {
    id: "conformal-pace",
    num: "03",
    shortTitle: "Residual ML and ACI",
    title:
      "Residual gradient boosting, OnlineACI, and why a neural net lost on 86 races",
    subtitle:
      "Combining a state-space filter with residual trees and adaptive conformal prediction beats end-to-end neural networks on tabular telemetry.",
    puzzle:
      "The M1-v2 Kalman filter assumes pace degrades linearly with tyre age. In practice, sector 3 can overheat early, dirty air grows inside 0.8 seconds, and rain changes grip within a minute. Even so, a neural network trained on lap times scored worse than boosted trees on unseen 2025 and 2026 races.",
    steps: [
      {
        heading: "1. Predict the Kalman residual",
        body: "Rather than making ML re-learn circuit length and fuel burn, ML-1 predicts only the error left by M1-v2, defined as r(t+h) = y_actual(t+h) - y_Kalman(t+h). From 24 causal features including sector drifts, speed-trap delta, field residual, and DRS gap, shallow regularized gradient-boosted trees model thresholds that linear filters miss.",
      },
      {
        heading: "2. Why boosted trees beat the 64-32 MLP out of sample",
        body: "Across 40 training races and roughly 40,000 clean laps, telemetry features have step changes such as DRS opening below 1.000s. Decision trees split on those thresholds without smoothing over them. On unseen holdouts, ML-1 GBDT beat the 64-32 ReLU MLP with 0.379s versus 0.395s MAE in 2025 and 0.606s versus 0.644s in 2026, so the MLP did not ship.",
      },
      {
        heading: "3. Adaptive conformal bands with OnlineACI and CQR",
        body: "Fixed Gaussian intervals lose coverage during rain or regulation changes. Online Adaptive Conformal Inference, or OnlineACI, adjusts an interval multiplier q after each completed lap. When a lap falls outside the 80% band, q widens; when it lands inside, q tightens. Conformalized Quantile Regression, ML-6 CQR, fits asymmetric 10th and 90th quantile trees, cutting the 80% Winkler score from 2.191s to 2.021s in 2025 and from 4.050s to 3.835s in 2026.",
      },
    ],
    equationTitle: "Hybrid residual forecast and OnlineACI feedback law",
    equationLines:
      "Forecast:   y_hat(t+h) = y_Kalman(t+h) + f_GBDT(x_t)\nOnlineACI:  q_(t+1)    = clip( q_t + (gamma / h) * (miss_t - alpha), 0.55, 3.5 )\nCQR (ML-6): C_t        = [ y_Kalman + q_0.10(x_t) - m_t,  y_Kalman + q_0.90(x_t) + m_t ]",
    symbolLegend: [
      {
        sym: "f_GBDT(x_t)",
        meaning: "Shallow boosted-tree correction to the Kalman baseline.",
      },
      {
        sym: "alpha",
        meaning: "Target miscoverage rate, where 0.20 targets 80% coverage.",
      },
      {
        sym: "miss_t",
        meaning:
          "1 if the resolved lap fell outside the forecast band, 0 if inside.",
      },
      {
        sym: "Winkler80",
        meaning:
          "Proper interval score penalizing both wide bands and missed laps.",
      },
    ],
    verdict:
      "Adjust alpha and adaptation speed gamma in the lab on the right using 5-lap-ahead race forecasts. Setting gamma = 0 holds the multiplier fixed and loses coverage during pace shifts, while positive gamma pulls coverage back toward 80%.",
  },
  {
    id: "survival-cliff",
    num: "04",
    shortTitle: "Survival and hazards",
    title:
      "Right-censoring and why ML works on tyre cliffs but fails on Safety Cars",
    subtitle:
      "The same discrete-time survival framework explains why ML-5 gradient boosting beat the baseline on tyre cliffs while ML-4 lost on Safety Cars.",
    puzzle:
      "Suppose you want to predict when Soft tyres hit a 0.65s thermal cliff. Most drivers pit before a cliff occurs. Training only on stints that reached a cliff introduces selection bias because pit stops censor the longest clean stints.",
    steps: [
      {
        heading: "1. Right-censoring and the person-lap risk set",
        body: "Survival analysis handles censoring lap by lap. Given that a car has not hit the cliff through Lap t, what is the conditional probability h(t | x) that it hits the cliff in the next 3 laps? Every clean lap before a pit stop counts as a survival observation with y = 0. Once a tyre drops off, later laps leave the risk set so the model never double-counts the same cliff.",
      },
      {
        heading: "2. Computing cumulative survival S(t) from hazard h(t)",
        body: "Reaching Lap 20 without a tyre cliff requires surviving every preceding lap from 1 to 20. Multiplying 1 - h(u) across laps gives the non-increasing survival curve S(t). The lap where S(t) crosses 50% is the median cliff life.",
      },
      {
        heading: "3. Signal-to-noise determines when ML beats baselines",
        body: "Tyre cliffs show precursors before pace collapses, including rising sector 2 and sector 3 times and positive M1 residuals. Across 86 Grand Prix, CLIFF-GBDT beat the logistic baseline DS0 with PR-AUC 0.537 versus 0.491 in 2025 and 0.562 versus 0.522 in 2026. Safety Cars behave differently because a barrier crash on Lap 31 leaves no lap-time precursor on Lap 30. Gradient-boosted trees overfit training noise and worsened log-loss in both unseen seasons, so the regularized circuit prior SCB1 stayed in production.",
      },
    ],
    equationTitle: "Discrete-time survival hazard and cumulative survival",
    equationLines:
      "Hazard:    h(t | x_t) = P( Cliff in [t+1, t+3]  |  Survived through t, x_t )\nSurvival:  S(t)       = Product_(u=1..t) [ 1 - h(u | x_u) ]",
    symbolLegend: [
      {
        sym: "h(t | x)",
        meaning: "Conditional probability of cliff onset in the next 3 laps.",
      },
      {
        sym: "S(t)",
        meaning:
          "Probability a tyre survives to stint lap t without losing 0.65s or more.",
      },
      {
        sym: "PR-AUC",
        meaning:
          "Precision-Recall area, suited to events occurring on fewer than 15% of laps.",
      },
      {
        sym: "LogLoss",
        meaning: "Proper scoring rule that penalizes overconfident misses.",
      },
    ],
    verdict:
      "Out-of-sample scoring decides what ships. ML-5 CLIFF-GBDT improved PR-AUC and log-loss in both holdout seasons, whereas ML-4 Safety Car trees hurt calibration.",
  },
  {
    id: "game-theory-crn",
    num: "05",
    shortTitle: "CRN and Nash games",
    title: "Common Random Numbers, Stackelberg, and Nash pit strategy",
    subtitle:
      "How variance reduction lets 200 simulated races beat 10,000 independent runs, and why pit strategy is a coupled two-player game.",
    puzzle:
      "Suppose you compare pitting on Lap 13 against Lap 15. Run 200 independent Monte Carlo races for each option and one batch can draw two extra Safety Cars by chance. That random swing of 3 points hides a 0.4-point undercut gain.",
    steps: [
      {
        heading: "1. Common Random Numbers cancel shared noise",
        body: "For two random payoffs X and Y, Var(X - Y) = Var(X) + Var(Y) - 2 Cov(X, Y). Reusing the same pre-sampled draws for Safety Cars, lap-time noise, pit-stop duration, and rival stops across Lap 13 and Lap 15 pushes Cov(X, Y) toward 1. Shared incident noise cancels out, leaving the strategy difference.",
      },
      {
        heading: "2. Why single-car models miss rival undercuts",
        body: "Holding the rival behind to a static pit probability ignores their response. If P2 pits on Lap 13 and gains 1.6 seconds on fresh tyres, P1 loses track position by staying out on Lap 14. Both cars interact through a payoff bimatrix U_ego(i, j) and U_rival(i, j).",
      },
      {
        heading: "3. Stackelberg, mixed Nash, and teammate splits",
        body: "Pit entry happens lap by lap, so the first car to pit is the Stackelberg leader. The rival observes that stop and chooses its best response on the next lap. When no pure dominant strategy exists, iterative regret matching computes the mixed-strategy Nash weights. When both cars race for the same team, the solver maximizes U_ego + U_rival to find split strategies that avoid double-stacking.",
      },
    ],
    equationTitle: "CRN variance collapse, Stackelberg, and regret matching",
    equationLines:
      "CRN Variance:   Var(U_13 - U_15) = Var(U_13) + Var(U_15) - 2 Cov(U_13, U_15)\nStackelberg:    i* = argmax_i  U_ego( i,  argmax_j U_rival(i, j) )\nRegret Match:   p_(t+1)(a) = max(0, R_t(a)) / Sum_b max(0, R_t(b))",
    symbolLegend: [
      {
        sym: "Cov(U_13, U_15)",
        meaning:
          "Positive covariance created by reusing identical random draws.",
      },
      {
        sym: "argmax_j U_rival",
        meaning: "Rival's best-response pit lap after seeing your choice i.",
      },
      {
        sym: "R_t(a)",
        meaning: "Cumulative counterfactual regret of not playing action a.",
      },
      {
        sym: "U_ego + U_rival",
        meaning:
          "Constructor-points objective used to coordinate two teammates.",
      },
    ],
    verdict:
      "Move Midfield traffic cost from 0.2s to 1.6s in the lab on the right to see the equilibrium switch from an undercut to an overcut.",
  },
  {
    id: "quali-econometrics",
    num: "06",
    shortTitle: "Qualifying econometrics",
    title: "Qualifying survivorship bias, fixed effects, and clean-air release",
    subtitle:
      "Why pooling Q1, Q2, and Q3 lap times exaggerates track evolution, and how ring-phase kinematics find clean air among 15 rivals.",
    puzzle:
      "In Bahrain Qualifying, the median lap drops 1.08 seconds from 1:31.92 in Q1 to 1:30.84 in Q3. Track grip explains only part of that drop. Q1 and Q2 eliminate the ten slowest cars, so Q3 averages include only the ten fastest chassis.",
    steps: [
      {
        heading: "1. Within-driver differencing removes survivorship bias",
        body: "Each car has an unobserved baseline pace alpha_i. Subtracting Driver i's first clean push lap from Driver i's later push laps cancels alpha_i. Filtering to laps within 103% of session best drops aborted and cool-down laps, and Huber regression on the within-driver differences estimates track evolution.",
      },
      {
        heading: "2. Dropping track temperature inside a single session",
        body: "In sunset sessions such as Bahrain, track temperature drops nearly linearly with clock time. Including both elapsed_min and track_temp in one session causes multicollinearity, making fitted coefficients unstable and raising Q3 error. Fitting a regularized Huber slope on elapsed time alone cuts unseen Q3 holdout RMSE by 44% at Sakhir, from 1.047s to 0.583s, and by 63% at Silverstone, from 0.910s to 0.341s.",
      },
      {
        heading: "3. Ring-phase traffic projection",
        body: "Waiting until the final 90 seconds of Q3 maximizes grip, unless your car catches a slow cool-down car in a corner. Representing the closed GPS circuit as a phase phi in [0, 1), Pitwall projects every rival's out-lap at 1.20 times reference pace and push-lap pace across 6 checkpoints for each release second, balancing dirty-air loss against track evolution.",
      },
    ],
    equationTitle: "Within-driver fixed-effects evolution and circular gap",
    equationLines:
      "First difference:  y_(i,t2) - y_(i,t1) = beta_evo * (t2 - t1) + (eps_2 - eps_1)\nCircular gap:      gap_ahead(t)        = ((phi_rival(t) - phi_ego(t)) mod 1) * T_ref",
    symbolLegend: [
      {
        sym: "beta_evo",
        meaning:
          "Track evolution grip gain in seconds per minute; negative means faster.",
      },
      {
        sym: "103% filter",
        meaning:
          "Drops cool-down and aborted laps that would skew the Huber slope.",
      },
      {
        sym: "phi(t)",
        meaning: "Normalized lap phase around the closed GPS loop in [0, 1).",
      },
      {
        sym: "T_ref",
        meaning:
          "Reference flying-lap duration converting phase gap into seconds ahead.",
      },
    ],
    verdict:
      "Raise the Required clean-air gap ahead slider on the right to see how tighter spacing narrows a 120-second Q3 window to one or two usable release slots.",
  },
];

const s = stylex.create({
  wrapper: {
    display: "flex",
    flexDirection: "column",
    gap: "32px",
  },
  // Horizontal Editorial Chapter Selector Strip
  chapterNav: {
    display: "grid",
    gridTemplateColumns: "repeat(6, minmax(0, 1fr))",
    borderTopWidth: "1px",
    borderTopStyle: "solid",
    borderTopColor: tokens.borderSubtle,
    borderBottomWidth: "1px",
    borderBottomStyle: "solid",
    borderBottomColor: tokens.borderSubtle,
    "@media (max-width: 960px)": {
      gridTemplateColumns: "repeat(2, minmax(0, 1fr))",
    },
  },
  chapBtn: {
    padding: "14px 12px",
    borderWidth: 0,
    borderRightWidth: "1px",
    borderRightStyle: "solid",
    borderRightColor: tokens.borderSubtle,
    borderBottomWidth: "2px",
    borderBottomStyle: "solid",
    borderBottomColor: "transparent",
    backgroundColor: "transparent",
    color: tokens.textMuted,
    textAlign: "left",
    cursor: "pointer",
    display: "flex",
    flexDirection: "column",
    gap: "4px",
  },
  chapBtnActive: {
    borderBottomColor: tokens.accentPapaya,
    backgroundColor: tokens.bgSurface,
    color: tokens.textPrimary,
  },
  chapNum: {
    fontFamily: "var(--font-mono)",
    fontSize: "11px",
    fontWeight: 700,
    color: tokens.accentPapaya,
  },
  chapLabel: {
    fontFamily: "var(--font-display)",
    fontSize: "13.5px",
    fontWeight: 600,
  },
  // Two-column Distill-style Editorial + Sticky Interactive Lab
  editorialGrid: {
    display: "grid",
    gridTemplateColumns: "1.05fr 0.95fr",
    gap: "44px",
    alignItems: "start",
    "@media (max-width: 1024px)": {
      gridTemplateColumns: "1fr",
      gap: "32px",
    },
  },
  essayCol: {
    display: "flex",
    flexDirection: "column",
    gap: "24px",
  },
  essayTitle: {
    margin: 0,
    fontFamily: "var(--font-display)",
    fontSize: "clamp(1.75rem, 3vw, 2.5rem)",
    fontWeight: 700,
    letterSpacing: "-0.035em",
    lineHeight: 1.08,
    color: tokens.textPrimary,
  },
  essaySubtitle: {
    margin: 0,
    fontSize: "17px",
    lineHeight: 1.58,
    color: tokens.textMuted,
  },
  puzzleCallout: {
    padding: "18px 20px",
    borderLeftWidth: "3px",
    borderLeftStyle: "solid",
    borderLeftColor: tokens.accentPapaya,
    backgroundColor: tokens.bgSurface,
    display: "flex",
    flexDirection: "column",
    gap: "6px",
  },
  puzzleTag: {
    fontFamily: "var(--font-mono)",
    fontSize: "11px",
    fontWeight: 700,
    color: tokens.accentPapaya,
    letterSpacing: "0.04em",
  },
  prose: {
    margin: 0,
    fontSize: "15.5px",
    lineHeight: 1.72,
    color: tokens.textPrimary,
    maxWidth: "62ch",
  },
  stepBlock: {
    display: "flex",
    flexDirection: "column",
    gap: "8px",
  },
  stepHeading: {
    margin: 0,
    fontFamily: "var(--font-display)",
    fontSize: "18px",
    fontWeight: 700,
    letterSpacing: "-0.015em",
    color: tokens.textPrimary,
  },
  equationCard: {
    padding: "18px 20px",
    borderTopWidth: "1px",
    borderTopStyle: "solid",
    borderTopColor: tokens.borderStrong,
    borderBottomWidth: "1px",
    borderBottomStyle: "solid",
    borderBottomColor: tokens.borderSubtle,
    backgroundColor: tokens.bgSurface,
    display: "flex",
    flexDirection: "column",
    gap: "12px",
  },
  eqPre: {
    margin: 0,
    fontFamily: "var(--font-mono)",
    fontSize: "12.5px",
    lineHeight: 1.7,
    color: tokens.accentBlue,
    whiteSpace: "pre-wrap",
    overflowX: "auto",
  },
  symGrid: {
    display: "grid",
    gridTemplateColumns: "1fr 1fr",
    gap: "10px 18px",
    paddingTop: "10px",
    borderTopWidth: "1px",
    borderTopStyle: "solid",
    borderTopColor: tokens.borderSubtle,
    "@media (max-width: 640px)": {
      gridTemplateColumns: "1fr",
    },
  },
  symRow: {
    fontSize: "13px",
    lineHeight: 1.5,
    color: tokens.textMuted,
  },
  verdictBox: {
    padding: "16px 18px",
    borderRadius: "8px",
    borderWidth: "1px",
    borderStyle: "solid",
    borderColor: tokens.borderSubtle,
    backgroundColor: tokens.bgPanel,
    fontSize: "14px",
    lineHeight: 1.62,
    color: tokens.textPrimary,
  },
  // Sticky Right Interactive Workbench
  labCol: {
    position: "sticky",
    top: "84px",
    padding: "22px",
    borderRadius: "12px",
    borderWidth: "1px",
    borderStyle: "solid",
    borderColor: tokens.borderStrong,
    backgroundColor: tokens.bgSurface,
    display: "flex",
    flexDirection: "column",
    gap: "18px",
    "@media (max-width: 1024px)": {
      position: "static",
    },
  },
  labTitle: {
    margin: 0,
    fontFamily: "var(--font-display)",
    fontSize: "19px",
    fontWeight: 700,
    letterSpacing: "-0.02em",
    color: tokens.textPrimary,
  },
  labSub: {
    margin: "4px 0 0",
    fontSize: "13.5px",
    lineHeight: 1.55,
    color: tokens.textMuted,
  },
  controlsStack: {
    display: "flex",
    flexDirection: "column",
    gap: "12px",
  },
  toggleRow: {
    display: "flex",
    flexWrap: "wrap",
    gap: "8px",
  },
  toggleBtn: {
    padding: "7px 12px",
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
  toggleBtnOn: {
    borderColor: tokens.accentPapaya,
    backgroundColor: "rgba(255, 77, 0, 0.14)",
    color: tokens.textPrimary,
  },
  sliderLbl: {
    display: "flex",
    flexDirection: "column",
    gap: "6px",
    fontFamily: "var(--font-mono)",
    fontSize: "11.5px",
    color: tokens.textMuted,
  },
  kpiStrip: {
    display: "grid",
    gridTemplateColumns: "repeat(auto-fit, minmax(135px, 1fr))",
    gap: "12px",
    paddingTop: "12px",
    borderTopWidth: "1px",
    borderTopStyle: "solid",
    borderTopColor: tokens.borderSubtle,
  },
  kpiLbl: {
    fontSize: "11px",
    color: tokens.textMuted,
  },
  kpiVal: {
    marginTop: "3px",
    fontFamily: "var(--font-mono)",
    fontSize: "16px",
    fontWeight: 700,
    color: tokens.textPrimary,
    fontVariantNumeric: "tabular-nums",
  },
  table: {
    width: "100%",
    borderCollapse: "collapse",
    fontFamily: "var(--font-mono)",
    fontSize: "12px",
  },
  th: {
    padding: "8px 8px",
    borderBottomWidth: "1px",
    borderBottomStyle: "solid",
    borderBottomColor: tokens.borderSubtle,
    textAlign: "left",
    color: tokens.textMuted,
    fontSize: "11px",
  },
  td: {
    padding: "8px 8px",
    borderBottomWidth: "1px",
    borderBottomStyle: "solid",
    borderBottomColor: tokens.borderSubtle,
    fontVariantNumeric: "tabular-nums",
  },
  chapterFooter: {
    display: "flex",
    justifyContent: "space-between",
    paddingTop: "20px",
    borderTopWidth: "1px",
    borderTopStyle: "solid",
    borderTopColor: tokens.borderSubtle,
  },
  nextBtn: {
    padding: "9px 16px",
    borderRadius: "999px",
    borderWidth: "1px",
    borderStyle: "solid",
    borderColor: tokens.borderStrong,
    backgroundColor: "transparent",
    color: tokens.textPrimary,
    fontSize: "13px",
    fontWeight: 600,
    cursor: "pointer",
  },
});

export function FirstPrinciplesCompanion(props: FirstPrinciplesCompanionProps) {
  // Interactive Lab 1: Signal Decomposition
  const [excludeAnomalies, setExcludeAnomalies] = createSignal(true);
  const [applyFuel, setApplyFuel] = createSignal(true);
  const [zThresh, setZThresh] = createSignal(3.0);

  // Interactive Lab 2: Kalman Filter
  const [obsVarR, setObsVarR] = createSignal(0.12);
  const [procQ, setProcQ] = createSignal(0.02);
  const [forgetLam, setForgetLam] = createSignal(0.95);

  // Interactive Lab 3: OnlineACI
  const [aciAlpha, setAciAlpha] = createSignal(0.2);
  const [aciGamma, setAciGamma] = createSignal(0.04);

  // Interactive Lab 4: Tyre Cliff Survival
  const [survCompound, setSurvCompound] = createSignal<
    "SOFT" | "MEDIUM" | "HARD"
  >("SOFT");
  const [survTemp, setSurvTemp] = createSignal(34);
  const [survDeg, setSurvDeg] = createSignal(0.11);

  // Interactive Lab 5: 2x2 Nash Undercut Game
  const [pitLossS, setPitLossS] = createSignal(22.0);
  const [undercutGainS, setUndercutGainS] = createSignal(1.5);
  const [trafficCostS, setTrafficCostS] = createSignal(0.4);

  // Interactive Lab 6: Qualifying Gap Threshold
  const [gapThresholdS, setGapThresholdS] = createSignal(3.0);

  const chapter = createMemo(
    () => CHAPTERS.find((c) => c.id === props.activeTopic) ?? CHAPTERS[0],
  );
  const chapterIndex = createMemo(() =>
    Math.max(
      0,
      CHAPTERS.findIndex((c) => c.id === props.activeTopic),
    ),
  );

  // Isolate the longest continuous single-compound stint so OLS never fits across a pit-stop step.
  const activeStintMeta = createMemo(() => {
    const scored = props.bundle?.scored_target_h5 ?? [];
    if (scored.length < 6) {
      return {
        compound: "MEDIUM",
        points: Array.from({ length: 18 }, (_, i) => {
          const lap = i + 1;
          const isAnom = lap === 9;
          return {
            lap,
            rawLapS: 96.8 - 0.06 * lap + 0.085 * lap + (isAnom ? 18.0 : 0),
            isAnomaly: isAnom,
          };
        }),
      };
    }
    const stints: (typeof scored)[] = [];
    let current: typeof scored = [];
    for (const pt of scored) {
      const prev = current[current.length - 1];
      if (
        !prev ||
        (pt.compound === prev.compound && pt.target_lap - prev.target_lap <= 2)
      ) {
        current.push(pt);
      } else {
        stints.push(current);
        current = [pt];
      }
    }
    if (current.length > 0) stints.push(current);
    const best = stints.reduce(
      (a, b) => (b.length > a.length ? b : a),
      stints[0],
    );
    const spikeIdx = Math.max(2, Math.floor(best.length / 2));
    return {
      compound: best[0]?.compound ?? "MEDIUM",
      points: best.map((pt, idx) => ({
        lap: pt.target_lap,
        rawLapS: pt.actual_lap_s + (idx === spikeIdx ? 16.5 : 0),
        isAnomaly: idx === spikeIdx,
      })),
    };
  });

  const signalPoints = createMemo<SignalPoint[]>(
    () => activeStintMeta().points,
  );

  const lab1Res = createMemo(() =>
    fitSignalRegression(signalPoints(), {
      excludeAnomalies: excludeAnomalies(),
      applyFuelCorrection: applyFuel(),
      fuelRateSPerLap: 0.06,
      zThreshold: zThresh(),
    }),
  );

  const kalmanSeries = createMemo(() => {
    const scored = props.bundle?.scored_target_h5 ?? [];
    if (scored.length >= 6) {
      return scored.map((pt) => ({
        lap: pt.target_lap,
        lapS: pt.actual_lap_s,
      }));
    }
    return Array.from({ length: 18 }, (_, i) => ({
      lap: i + 1,
      lapS: 96.0 + 0.07 * i + (i >= 11 ? 1.15 : 0),
    }));
  });

  const lab2Res = createMemo(() =>
    runOnlineKalman2State(kalmanSeries(), {
      obsVarR: obsVarR(),
      processDriftQ: procQ(),
      forgettingLambda: forgetLam(),
    }),
  );

  const lab3Res = createMemo(() =>
    simulateOnlineAciReplay(props.bundle?.scored_target_h5 ?? [], {
      targetAlpha: aciAlpha(),
      stepGamma: aciGamma(),
    }),
  );

  const lab4Res = createMemo(() =>
    computeTyreCliffSurvival({
      compound: survCompound(),
      trackTempC: survTemp(),
      degSlopeSPerLap: survDeg(),
    }),
  );

  const lab5Res = createMemo(() =>
    solveInteractiveNash2x2({
      pitLossS: pitLossS(),
      undercutGainS: undercutGainS(),
      trafficCostS: trafficCostS(),
    }),
  );

  const lab6Res = createMemo(() =>
    evaluateTrafficGapWindow(
      props.qualiBundle?.release_window.slots ?? [],
      gapThresholdS(),
    ),
  );

  createEffect(
    () => survCompound(),
    (comp) => {
      setSurvDeg(comp === "SOFT" ? 0.11 : comp === "MEDIUM" ? 0.07 : 0.045);
    },
  );

  return (
    <div {...stylex.attrs(s.wrapper)} aria-label="First-Principles Field Guide">
      {/* Chapter Selector Strip */}
      <nav {...stylex.attrs(s.chapterNav)} aria-label="Field guide chapters">
        <For each={CHAPTERS}>
          {(ch) => (
            <button
              type="button"
              id={`companion-topic-${ch.id}`}
              aria-pressed={props.activeTopic === ch.id ? "true" : "false"}
              {...stylex.attrs(
                s.chapBtn,
                props.activeTopic === ch.id && s.chapBtnActive,
              )}
              onClick={() => props.onSelectTopic(ch.id)}
            >
              <span {...stylex.attrs(s.chapNum)}>CHAPTER {ch.num}</span>
              <span {...stylex.attrs(s.chapLabel)}>{ch.shortTitle}</span>
            </button>
          )}
        </For>
      </nav>

      {/* Editorial Essay (Left) + Sticky Interactive Proof Workbench (Right) */}
      <div {...stylex.attrs(s.editorialGrid)}>
        <article {...stylex.attrs(s.essayCol)}>
          <div>
            <h1 {...stylex.attrs(s.essayTitle)}>{chapter().title}</h1>
            <p
              {...stylex.attrs(s.essaySubtitle)}
              style={{ "margin-top": "12px" }}
            >
              {chapter().subtitle}
            </p>
          </div>

          <div {...stylex.attrs(s.puzzleCallout)}>
            <span {...stylex.attrs(s.puzzleTag)}>RACE-DAY PROBLEM</span>
            <p {...stylex.attrs(s.prose)}>{chapter().puzzle}</p>
          </div>

          <For each={chapter().steps}>
            {(step) => (
              <section {...stylex.attrs(s.stepBlock)}>
                <h2 {...stylex.attrs(s.stepHeading)}>{step.heading}</h2>
                <p {...stylex.attrs(s.prose)}>{step.body}</p>
              </section>
            )}
          </For>

          <section
            {...stylex.attrs(s.equationCard)}
            aria-label="Mathematical formulation"
          >
            <strong
              style={{
                "font-family": "var(--font-display)",
                "font-size": "15px",
              }}
            >
              {chapter().equationTitle}
            </strong>
            <pre {...stylex.attrs(s.eqPre)}>{chapter().equationLines}</pre>
            <div {...stylex.attrs(s.symGrid)}>
              <For each={chapter().symbolLegend}>
                {(item) => (
                  <div {...stylex.attrs(s.symRow)}>
                    <code style={{ color: "#f5f6f8", "font-weight": "600" }}>
                      {item.sym}
                    </code>
                    : {item.meaning}
                  </div>
                )}
              </For>
            </div>
          </section>

          <div {...stylex.attrs(s.verdictBox)}>
            <strong style={{ color: "#00d084" }}>Pit-wall takeaway: </strong>
            {chapter().verdict}
          </div>

          <div {...stylex.attrs(s.chapterFooter)}>
            <button
              type="button"
              {...stylex.attrs(s.nextBtn)}
              disabled={chapterIndex() === 0}
              onClick={() => {
                const prev = CHAPTERS[chapterIndex() - 1];
                if (prev) props.onSelectTopic(prev.id);
              }}
            >
              Previous chapter
            </button>
            <button
              type="button"
              {...stylex.attrs(s.nextBtn)}
              disabled={chapterIndex() === CHAPTERS.length - 1}
              onClick={() => {
                const next = CHAPTERS[chapterIndex() + 1];
                if (next) props.onSelectTopic(next.id);
              }}
            >
              Next chapter
            </button>
          </div>
        </article>

        {/* Sticky Interactive Workbench Paired 1:1 with Active Chapter */}
        <aside
          {...stylex.attrs(s.labCol)}
          aria-label="Interactive proof workbench"
        >
          <Show when={props.activeTopic === "signal-causality"}>
            <div>
              <h2 {...stylex.attrs(s.labTitle)}>
                Live lab: remove fuel burn and spikes
              </h2>
              <p {...stylex.attrs(s.labSub)}>
                Toggle fuel normalization and anomaly masking on{" "}
                {props.bundle?.year ?? 2025} {props.bundle?.circuit ?? "Sakhir"}{" "}
                laps to see the regression slope shift when fuel confounding is
                removed.
              </p>
            </div>
            <div {...stylex.attrs(s.controlsStack)}>
              <div {...stylex.attrs(s.toggleRow)}>
                <button
                  type="button"
                  id="lab1-toggle-anomalies"
                  {...stylex.attrs(
                    s.toggleBtn,
                    excludeAnomalies() && s.toggleBtnOn,
                  )}
                  onClick={() => setExcludeAnomalies((v) => !v)}
                >
                  {excludeAnomalies()
                    ? "Mask Safety Car and pit spike: ON"
                    : "Mask Safety Car and pit spike: OFF"}
                </button>
                <button
                  type="button"
                  id="lab1-toggle-fuel"
                  {...stylex.attrs(s.toggleBtn, applyFuel() && s.toggleBtnOn)}
                  onClick={() => setApplyFuel((v) => !v)}
                >
                  {applyFuel()
                    ? "Fuel burn (-0.06s/L): ON"
                    : "Fuel burn (-0.06s/L): OFF"}
                </button>
              </div>
              <label {...stylex.attrs(s.sliderLbl)}>
                <span>MAD outlier threshold: {zThresh().toFixed(1)}σ</span>
                <input
                  type="range"
                  min="1.5"
                  max="6.0"
                  step="0.5"
                  value={String(zThresh())}
                  onInput={(e) => setZThresh(Number(e.currentTarget.value))}
                />
              </label>
            </div>
            <div {...stylex.attrs(s.kpiStrip)}>
              <div>
                <div {...stylex.attrs(s.kpiLbl)}>Estimated wear slope</div>
                <div {...stylex.attrs(s.kpiVal)}>
                  {lab1Res().slopeSPerLap >= 0 ? "+" : ""}
                  {lab1Res().slopeSPerLap.toFixed(4)} s/L
                </div>
              </div>
              <div>
                <div {...stylex.attrs(s.kpiLbl)}>Fit R-squared</div>
                <div {...stylex.attrs(s.kpiVal)}>
                  {(lab1Res().rSquared * 100).toFixed(1)}%
                </div>
              </div>
              <div>
                <div {...stylex.attrs(s.kpiLbl)}>Kept / masked laps</div>
                <div {...stylex.attrs(s.kpiVal)}>
                  {lab1Res().usedPoints.length} / {lab1Res().excludedCount}
                </div>
              </div>
            </div>
            <svg
              viewBox="0 0 540 210"
              width="100%"
              height="210"
              role="img"
              aria-label="Signal decomposition plot"
            >
              <rect
                x="28"
                y="10"
                width="496"
                height="170"
                fill="rgba(255,255,255,0.03)"
                rx="6"
              />
              {(() => {
                const pts = lab1Res().usedPoints;
                if (pts.length < 2) return null;
                const minX = Math.min(...pts.map((p) => p.lap));
                const maxX = Math.max(...pts.map((p) => p.lap), minX + 1);
                const minY = Math.min(...pts.map((p) => p.y)) - 0.4;
                const maxY = Math.max(...pts.map((p) => p.y)) + 0.4;
                const sx = (x: number) =>
                  42 + ((x - minX) / (maxX - minX)) * 468;
                const sy = (y: number) =>
                  170 - ((y - minY) / Math.max(maxY - minY, 0.2)) * 148;
                const y0 = lab1Res().interceptS + lab1Res().slopeSPerLap * minX;
                const y1 = lab1Res().interceptS + lab1Res().slopeSPerLap * maxX;
                return (
                  <>
                    <line
                      x1={sx(minX)}
                      y1={sy(y0)}
                      x2={sx(maxX)}
                      y2={sy(y1)}
                      stroke="#ff4d00"
                      stroke-width="2.4"
                    />
                    <For each={pts}>
                      {(pt) => (
                        <circle
                          cx={sx(pt.lap)}
                          cy={sy(pt.y)}
                          r="4"
                          fill="#38bdf8"
                        />
                      )}
                    </For>
                  </>
                );
              })()}
              <text
                x="34"
                y="198"
                fill="#9298a6"
                font-size="10.5"
                font-family="monospace"
              >
                {activeStintMeta().compound} stint, Laps{" "}
                {signalPoints()[0]?.lap ?? 1} to{" "}
                {signalPoints()[signalPoints().length - 1]?.lap ?? 18} · Orange
                line: fitted wear slope
              </text>
            </svg>
          </Show>

          <Show when={props.activeTopic === "kalman-state"}>
            <div>
              <h2 {...stylex.attrs(s.labTitle)}>
                Live lab: tune Kalman R, Q, and lambda
              </h2>
              <p {...stylex.attrs(s.labSub)}>
                Raise observation noise R to weight single-lap spikes less, or
                lower forgetting lambda to adapt faster to sudden tyre
                drop-offs.
              </p>
            </div>
            <div {...stylex.attrs(s.controlsStack)}>
              <label {...stylex.attrs(s.sliderLbl)}>
                <span>Observation noise R: {obsVarR().toFixed(2)} s²</span>
                <input
                  type="range"
                  min="0.02"
                  max="0.80"
                  step="0.02"
                  value={String(obsVarR())}
                  onInput={(e) => setObsVarR(Number(e.currentTarget.value))}
                />
              </label>
              <label {...stylex.attrs(s.sliderLbl)}>
                <span>Process drift Q: {procQ().toFixed(3)}</span>
                <input
                  type="range"
                  min="0.002"
                  max="0.12"
                  step="0.002"
                  value={String(procQ())}
                  onInput={(e) => setProcQ(Number(e.currentTarget.value))}
                />
              </label>
              <label {...stylex.attrs(s.sliderLbl)}>
                <span>Forgetting factor lambda: {forgetLam().toFixed(2)}</span>
                <input
                  type="range"
                  min="0.80"
                  max="1.00"
                  step="0.01"
                  value={String(forgetLam())}
                  onInput={(e) => setForgetLam(Number(e.currentTarget.value))}
                />
              </label>
            </div>
            <Show when={lab2Res().length > 0}>
              {(() => {
                const steps = lab2Res();
                const last = steps[steps.length - 1];
                const rmse = Math.sqrt(
                  steps.reduce(
                    (acc, st) => acc + st.innovationS * st.innovationS,
                    0,
                  ) / steps.length,
                );
                const minX = steps[0].lap;
                const maxX = Math.max(steps[steps.length - 1].lap, minX + 1);
                const allY = steps.flatMap((st) => [
                  st.observedS,
                  st.posteriorPaceS,
                ]);
                const minY = Math.min(...allY) - 0.3;
                const maxY = Math.max(...allY) + 0.3;
                const sx = (x: number) =>
                  40 + ((x - minX) / (maxX - minX)) * 472;
                const sy = (y: number) =>
                  170 - ((y - minY) / Math.max(maxY - minY, 0.2)) * 148;
                const line = steps
                  .map(
                    (st) =>
                      `${sx(st.lap).toFixed(1)},${sy(st.posteriorPaceS).toFixed(1)}`,
                  )
                  .join(" ");
                return (
                  <>
                    <div {...stylex.attrs(s.kpiStrip)}>
                      <div>
                        <div {...stylex.attrs(s.kpiLbl)}>1-step RMSE</div>
                        <div {...stylex.attrs(s.kpiVal)}>
                          {rmse.toFixed(3)} s
                        </div>
                      </div>
                      <div>
                        <div {...stylex.attrs(s.kpiLbl)}>Posterior slope</div>
                        <div {...stylex.attrs(s.kpiVal)}>
                          {last.posteriorSlopeS >= 0 ? "+" : ""}
                          {last.posteriorSlopeS.toFixed(3)} s/L
                        </div>
                      </div>
                      <div>
                        <div {...stylex.attrs(s.kpiLbl)}>80% band width</div>
                        <div {...stylex.attrs(s.kpiVal)}>
                          ±{last.bandHalfWidthS.toFixed(2)} s
                        </div>
                      </div>
                    </div>
                    <svg
                      viewBox="0 0 540 210"
                      width="100%"
                      height="210"
                      role="img"
                      aria-label="Kalman filter output"
                    >
                      <rect
                        x="28"
                        y="10"
                        width="496"
                        height="170"
                        fill="rgba(255,255,255,0.03)"
                        rx="6"
                      />
                      <polyline
                        fill="none"
                        stroke="#00d084"
                        stroke-width="2.4"
                        points={line}
                      />
                      <For each={steps}>
                        {(st) => (
                          <circle
                            cx={sx(st.lap)}
                            cy={sy(st.observedS)}
                            r="3.4"
                            fill="#f5f6f8"
                            opacity="0.85"
                          />
                        )}
                      </For>
                      <text
                        x="34"
                        y="198"
                        fill="#9298a6"
                        font-size="10.5"
                        font-family="monospace"
                      >
                        White: observed laps · Green: recursive Kalman posterior
                      </text>
                    </svg>
                  </>
                );
              })()}
            </Show>
          </Show>

          <Show when={props.activeTopic === "conformal-pace"}>
            <div>
              <h2 {...stylex.attrs(s.labTitle)}>
                Live lab: OnlineACI coverage vs sharpness
              </h2>
              <p {...stylex.attrs(s.labSub)}>
                Replay delayed-feedback OnlineACI on 5-lap-ahead forecasts.
                Compare static intervals at gamma = 0 against adaptive conformal
                calibration.
              </p>
            </div>
            <div {...stylex.attrs(s.controlsStack)}>
              <label {...stylex.attrs(s.sliderLbl)}>
                <span>
                  Target coverage: {((1 - aciAlpha()) * 100).toFixed(0)}% (alpha
                  = {aciAlpha().toFixed(2)})
                </span>
                <input
                  type="range"
                  min="0.10"
                  max="0.35"
                  step="0.05"
                  value={String(aciAlpha())}
                  onInput={(e) => setAciAlpha(Number(e.currentTarget.value))}
                />
              </label>
              <label {...stylex.attrs(s.sliderLbl)}>
                <span>Adaptation step gamma: {aciGamma().toFixed(2)}</span>
                <input
                  type="range"
                  min="0.00"
                  max="0.16"
                  step="0.02"
                  value={String(aciGamma())}
                  onInput={(e) => setAciGamma(Number(e.currentTarget.value))}
                />
              </label>
            </div>
            <div {...stylex.attrs(s.kpiStrip)}>
              <div>
                <div {...stylex.attrs(s.kpiLbl)}>Real coverage</div>
                <div {...stylex.attrs(s.kpiVal)}>
                  {(lab3Res().empiricalCoverage * 100).toFixed(1)}%
                </div>
              </div>
              <div>
                <div {...stylex.attrs(s.kpiLbl)}>Mean band width</div>
                <div {...stylex.attrs(s.kpiVal)}>
                  {lab3Res().meanWidthS.toFixed(2)} s
                </div>
              </div>
              <div>
                <div {...stylex.attrs(s.kpiLbl)}>Winkler score</div>
                <div {...stylex.attrs(s.kpiVal)}>
                  {lab3Res().meanWinklerS.toFixed(2)} s
                </div>
              </div>
              <div>
                <div {...stylex.attrs(s.kpiLbl)}>Final q_T</div>
                <div {...stylex.attrs(s.kpiVal)}>
                  {lab3Res().finalQ.toFixed(2)}x
                </div>
              </div>
            </div>
          </Show>

          <Show when={props.activeTopic === "survival-cliff"}>
            <div>
              <h2 {...stylex.attrs(s.labTitle)}>
                Live lab: tyre cliff survival curve S(t)
              </h2>
              <p {...stylex.attrs(s.labSub)}>
                Switch compounds and asphalt heat to watch how per-lap hazard
                h(t) compounds into cumulative survival probability S(t) across
                a 36-lap stint.
              </p>
            </div>
            <div {...stylex.attrs(s.controlsStack)}>
              <div {...stylex.attrs(s.toggleRow)}>
                <For each={["SOFT", "MEDIUM", "HARD"] as const}>
                  {(c) => (
                    <button
                      type="button"
                      {...stylex.attrs(
                        s.toggleBtn,
                        survCompound() === c && s.toggleBtnOn,
                      )}
                      onClick={() => setSurvCompound(c)}
                    >
                      {c}
                    </button>
                  )}
                </For>
              </div>
              <label {...stylex.attrs(s.sliderLbl)}>
                <span>Track temperature: {survTemp()}°C</span>
                <input
                  type="range"
                  min="22"
                  max="50"
                  step="1"
                  value={String(survTemp())}
                  onInput={(e) => setSurvTemp(Number(e.currentTarget.value))}
                />
              </label>
              <label {...stylex.attrs(s.sliderLbl)}>
                <span>Observed wear slope: +{survDeg().toFixed(3)} s/L</span>
                <input
                  type="range"
                  min="0.02"
                  max="0.18"
                  step="0.005"
                  value={String(survDeg())}
                  onInput={(e) => setSurvDeg(Number(e.currentTarget.value))}
                />
              </label>
            </div>
            <div {...stylex.attrs(s.kpiStrip)}>
              <div>
                <div {...stylex.attrs(s.kpiLbl)}>Median cliff lap, S = 50%</div>
                <div {...stylex.attrs(s.kpiVal)}>
                  Lap {lab4Res().medianCliffLap}
                </div>
              </div>
              <div>
                <div {...stylex.attrs(s.kpiLbl)}>Cliff risk by Lap 20</div>
                <div {...stylex.attrs(s.kpiVal)}>
                  {(lab4Res().probCliffByLap20 * 100).toFixed(1)}%
                </div>
              </div>
            </div>
            <svg
              viewBox="0 0 540 195"
              width="100%"
              height="195"
              role="img"
              aria-label="Survival probability curve"
            >
              <rect
                x="28"
                y="10"
                width="496"
                height="155"
                fill="rgba(255,255,255,0.03)"
                rx="6"
              />
              <line
                x1="28"
                y1="88"
                x2="524"
                y2="88"
                stroke="#2d3242"
                stroke-dasharray="4 4"
              />
              <polyline
                fill="none"
                stroke="#00d084"
                stroke-width="2.5"
                points={lab4Res()
                  .points.map(
                    (pt) =>
                      `${(28 + ((pt.stintLap - 1) / 35) * 496).toFixed(1)},${(165 - pt.survivalProb * 155).toFixed(1)}`,
                  )
                  .join(" ")}
              />
              <polyline
                fill="none"
                stroke="#ff2e4c"
                stroke-width="1.8"
                stroke-dasharray="4 3"
                points={lab4Res()
                  .points.map(
                    (pt) =>
                      `${(28 + ((pt.stintLap - 1) / 35) * 496).toFixed(1)},${(165 - pt.hazardProb * 155).toFixed(1)}`,
                  )
                  .join(" ")}
              />
              <text
                x="34"
                y="185"
                fill="#9298a6"
                font-size="10.5"
                font-family="monospace"
              >
                Green: survival S(t) · Red dashed: hazard h(t) · Midline: 50%
              </text>
            </svg>
          </Show>

          <Show when={props.activeTopic === "game-theory-crn"}>
            <div>
              <h2 {...stylex.attrs(s.labTitle)}>
                Live lab: 2x2 undercut vs overcut game
              </h2>
              <p {...stylex.attrs(s.labSub)}>
                Adjust pit loss, fresh-tyre pace gain, and midfield traffic to
                see when the equilibrium switches from undercut to overcut.
              </p>
            </div>
            <div {...stylex.attrs(s.controlsStack)}>
              <label {...stylex.attrs(s.sliderLbl)}>
                <span>Pit lane loss: {pitLossS().toFixed(1)}s</span>
                <input
                  type="range"
                  min="18"
                  max="26"
                  step="0.5"
                  value={String(pitLossS())}
                  onInput={(e) => setPitLossS(Number(e.currentTarget.value))}
                />
              </label>
              <label {...stylex.attrs(s.sliderLbl)}>
                <span>
                  Fresh-tyre undercut gain: +{undercutGainS().toFixed(1)} s/L
                </span>
                <input
                  type="range"
                  min="0.4"
                  max="2.5"
                  step="0.1"
                  value={String(undercutGainS())}
                  onInput={(e) =>
                    setUndercutGainS(Number(e.currentTarget.value))
                  }
                />
              </label>
              <label {...stylex.attrs(s.sliderLbl)}>
                <span>Midfield traffic cost: {trafficCostS().toFixed(1)}s</span>
                <input
                  type="range"
                  min="0.0"
                  max="1.8"
                  step="0.1"
                  value={String(trafficCostS())}
                  onInput={(e) =>
                    setTrafficCostS(Number(e.currentTarget.value))
                  }
                />
              </label>
            </div>
            <div {...stylex.attrs(s.kpiStrip)}>
              <div>
                <div {...stylex.attrs(s.kpiLbl)}>Equilibrium</div>
                <div {...stylex.attrs(s.kpiVal)}>
                  {lab5Res().equilibriumType === "PURE_NASH"
                    ? "Pure Nash"
                    : "Mixed Nash"}
                </div>
              </div>
              <div>
                <div {...stylex.attrs(s.kpiLbl)}>Nash box odds</div>
                <div {...stylex.attrs(s.kpiVal)}>
                  P1 {(lab5Res().nashP1BoxProb * 100).toFixed(0)}% · P2{" "}
                  {(lab5Res().nashP2BoxProb * 100).toFixed(0)}%
                </div>
              </div>
              <div>
                <div {...stylex.attrs(s.kpiLbl)}>
                  Stackelberg sequential call
                </div>
                <div {...stylex.attrs(s.kpiVal)}>
                  P1{" "}
                  {lab5Res().stackelbergP1Action === "BOX_EARLY"
                    ? "box early"
                    : "stay out"}
                  , P2{" "}
                  {lab5Res().stackelbergP2Response === "BOX_EARLY"
                    ? "box early"
                    : "stay out"}
                </div>
              </div>
            </div>
            <table {...stylex.attrs(s.table)}>
              <thead>
                <tr>
                  <th {...stylex.attrs(s.th)}>P1 \ P2</th>
                  <th {...stylex.attrs(s.th)}>P2 Box Early</th>
                  <th {...stylex.attrs(s.th)}>P2 Stay Out</th>
                </tr>
              </thead>
              <tbody>
                <tr>
                  <th {...stylex.attrs(s.th)}>P1 Box Early</th>
                  <td {...stylex.attrs(s.td)}>
                    {lab5Res().p1Payoffs[0][0].toFixed(2)} /{" "}
                    {lab5Res().p2Payoffs[0][0].toFixed(2)}
                  </td>
                  <td {...stylex.attrs(s.td)}>
                    {lab5Res().p1Payoffs[0][1].toFixed(2)} /{" "}
                    {lab5Res().p2Payoffs[0][1].toFixed(2)}
                  </td>
                </tr>
                <tr>
                  <th {...stylex.attrs(s.th)}>P1 Stay Out</th>
                  <td {...stylex.attrs(s.td)}>
                    {lab5Res().p1Payoffs[1][0].toFixed(2)} /{" "}
                    {lab5Res().p2Payoffs[1][0].toFixed(2)}
                  </td>
                  <td {...stylex.attrs(s.td)}>
                    {lab5Res().p1Payoffs[1][1].toFixed(2)} /{" "}
                    {lab5Res().p2Payoffs[1][1].toFixed(2)}
                  </td>
                </tr>
              </tbody>
            </table>
            <p {...stylex.attrs(s.labSub)}>{lab5Res().explanation}</p>
          </Show>

          <Show when={props.activeTopic === "quali-econometrics"}>
            <div>
              <h2 {...stylex.attrs(s.labTitle)}>
                Live lab: clean-air spacing vs release slots
              </h2>
              <p {...stylex.attrs(s.labSub)}>
                Tighten the minimum gap required ahead of your car in Q3 and see
                how quickly traffic closes the garage release window.
              </p>
            </div>
            <label {...stylex.attrs(s.sliderLbl)}>
              <span>
                Required clean-air gap ahead: {gapThresholdS().toFixed(2)}s
              </span>
              <input
                type="range"
                min="1.5"
                max="6.0"
                step="0.25"
                value={String(gapThresholdS())}
                onInput={(e) => setGapThresholdS(Number(e.currentTarget.value))}
              />
            </label>
            <div {...stylex.attrs(s.kpiStrip)}>
              <div>
                <div {...stylex.attrs(s.kpiLbl)}>Feasible slots</div>
                <div {...stylex.attrs(s.kpiVal)}>
                  {lab6Res().cleanSlotCount} / {lab6Res().totalSlots}
                </div>
              </div>
              <div>
                <div {...stylex.attrs(s.kpiLbl)}>Best release</div>
                <div {...stylex.attrs(s.kpiVal)}>
                  {lab6Res().bestSlotOffsetS !== null
                    ? `+${lab6Res().bestSlotOffsetS}s`
                    : "BLOCKED"}
                </div>
              </div>
              <div>
                <div {...stylex.attrs(s.kpiLbl)}>Expected lap delta</div>
                <div {...stylex.attrs(s.kpiVal)}>
                  {lab6Res().bestNetDeltaS !== null
                    ? `${lab6Res().bestNetDeltaS! >= 0 ? "+" : ""}${lab6Res().bestNetDeltaS!.toFixed(3)}s`
                    : "—"}
                </div>
              </div>
            </div>
          </Show>
        </aside>
      </div>
    </div>
  );
}
