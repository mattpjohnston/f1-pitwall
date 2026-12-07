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
    shortTitle: "Why lap times lie",
    title: "Why raw lap times lie: causality, confounding, and signal decomposition",
    subtitle:
      "Before a single machine learning model runs on a pit wall, you must untangle four physical forces hidden inside one stopwatch number.",
    puzzle:
      "Watch the timing screen during Stint 1 of the Bahrain Grand Prix. On Lap 3, Oscar Piastri runs a 1:37.9. Ten laps later, on badly worn tyres, he runs a 1:37.4. If you handed those raw lap times to a linear regression, the computer would conclude that tyres get faster as they wear out.",
    steps: [
      {
        heading: "1. Confounding hides the physics",
        body: "An F1 car starts a race carrying roughly 100 kg of fuel and burns close to 1.7 kg every lap. By Newton's second law (F = m a), a lighter car accelerates faster out of every corner and brakes later into every hairpin. Across most circuits, fuel burn cuts lap time by roughly 0.06 seconds per lap. Tyre rubber degradation pushes lap time upward in the opposite direction. When you observe only the sum, fuel burn masks tyre wear.",
      },
      {
        heading: "2. Outliers destroy squared-error loss",
        body: "Ordinary Least Squares minimizes the sum of squared residuals. One single Safety Car lap (+30 seconds) or pit-in lap (+21 seconds) creates a squared error of 900, pulling a linear trend completely off the clean racing pace. Masking neutralized and pit laps first, then applying a Median Absolute Deviation (MAD) filter, keeps occasional driver lockups from bending the degradation slope.",
      },
      {
        heading: "3. Strict causality forbids knowing the future",
        body: "Public motorsport stint tables store a lap_end column telling you the exact lap a driver eventually pitted. Using stint length or end-of-stint averages while training a live model is silent data leakage: on Lap 11 during a real race, nobody knows whether a driver will pit on Lap 14 or Lap 26. Every feature on APEX is computed strictly forward using only timestamps with finish_ts at or before the current lap.",
      },
    ],
    equationTitle: "Additive physical pace model",
    equationLines:
      "y_raw(t)   = alpha_car + beta_wear * age(t) - 0.06 * lap(t) + wake(gap) + eps(t)\ny_clean(t) = y_raw(t)  + 0.06 * (lap(t) - lap_ref)   [filtered to green, non-pit laps]",
    symbolLegend: [
      { sym: "alpha_car", meaning: "Fresh-tyre baseline pace of car and driver on that compound." },
      {
        sym: "beta_wear",
        meaning: "True tyre degradation slope in seconds lost per lap of rubber age.",
      },
      {
        sym: "-0.06 * lap(t)",
        meaning: "Known fuel mass burn benefit from F = ma (about 0.06 s/lap).",
      },
      {
        sym: "wake(gap)",
        meaning: "Aerodynamic downforce loss when following within ~1.6s of a rival.",
      },
    ],
    verdict:
      "Physics beats black-box ML when a law is known exactly. Subtracting fuel burn explicitly before fitting any model prevents sign flips and cuts parameter variance on brand-new circuits.",
  },
  {
    id: "kalman-state",
    num: "02",
    shortTitle: "Kalman filtering",
    title: "Estimating tyre wear on Lap 4: online Bayesian Kalman filtering from scratch",
    subtitle:
      "Why ordinary regression explodes early in a stint, and how recursive Gaussian updating tracks live pace and degradation in milliseconds.",
    puzzle:
      "A driver pits for fresh Hard tyres on Lap 15. By Lap 18, your race engineer asks: how fast are those Hards degrading? You have only three clean laps. If the driver hits a single gust of headwind on Lap 18 and loses 0.4 seconds, a 3-point regression line will scream that the tyre is losing +0.20 seconds per lap and panic-call an early second stop.",
    steps: [
      {
        heading: "1. Start from Bayes' rule instead of zero knowledge",
        body: "Before Lap 15 even begins, you already know from practice and earlier stints that Hard tyres at Bahrain typically degrade around +0.045 s/lap (plus or minus 0.02 s/lap), and you know the teammate's degradation rate on the same chassis. A Bayesian prior anchors your estimate on Lap 16 so a single noisy lap cannot hijack the slope.",
      },
      {
        heading: "2. The Kalman gain balances trust between prior and new lap",
        body: "Each time a clean lap finishes, the filter computes the innovation (observed lap minus predicted lap). It multiplies that surprise by the Kalman Gain K: if observation noise R is large (windy or traffic-heavy lap), K is small and the filter stays calm. If prior uncertainty P is large (early in a new stint), K is larger and the filter learns quickly.",
      },
      {
        heading: "3. Exponential forgetting handles non-stationary grip shifts",
        body: "Track rubber builds up, clouds cool the asphalt by 8°C, and brand-new 2026 circuits like Madring have zero historical data. Dividing prior covariance P by a forgetting factor lambda = 0.95 each lap gently down-weights old laps so the M1-v2 filter stays agile without throwing away stability.",
      },
    ],
    equationTitle: "Two-state recursive Kalman update (M1-v2)",
    equationLines:
      "State:    x_t       = [ pace_level_t,  deg_slope_t ]^T\nPredict:  P_(t|t-1) = (F P_(t-1) F^T) / lambda + Q\nGain:     K_t       = P_(t|t-1) H^T / (H P_(t|t-1) H^T + R)\nUpdate:   x_t       = x_(t|t-1) + K_t * (y_t - H x_(t|t-1))",
    symbolLegend: [
      {
        sym: "x_t",
        meaning: "Hidden 2D state: current car baseline pace and degradation slope (s/lap).",
      },
      {
        sym: "R",
        meaning: "Lap-to-lap observation noise variance (higher during traffic or wind).",
      },
      { sym: "Q", meaning: "Process drift allowing true pace to wander smoothly over a stint." },
      {
        sym: "lambda",
        meaning: "Forgetting factor (0.95) letting the filter adapt on cold 2026 tracks.",
      },
    ],
    verdict:
      "M1-v2 gives every car on the grid a live posterior mean AND covariance matrix on Lap 3. That covariance feeds directly into our 20-car Monte Carlo simulator.",
  },
  {
    id: "conformal-pace",
    num: "03",
    shortTitle: "Residual ML & ACI",
    title: "Residual gradient boosting, OnlineACI, and why a neural net lost on 86 races",
    subtitle:
      "How combining a physics state-space filter with residual trees and adaptive conformal prediction beats end-to-end deep learning on tabular motorsport data.",
    puzzle:
      "The M1-v2 Kalman filter assumes pace changes linearly with tyre age. Real racing is messier: sector 3 overheats first, dirty air compounds when following within 0.8 seconds, and rain changes grip in 90 seconds. Yet when you train a neural network directly on lap times, it actually performs WORSE on unseen 2025 and 2026 races.",
    steps: [
      {
        heading: "1. Predict the residual, never the raw lap time",
        body: "Instead of forcing a machine learning model to re-learn Bahrain's 90-second track length and fuel physics, ML-1 predicts only the residual error left behind by M1-v2: r(t+h) = y_actual(t+h) - y_Kalman(t+h). Using 24 strictly causal features (sector drifts, speed-trap delta, field clean residual, DRS gap), shallow regularized gradient-boosted trees capture sharp thresholds that linear filters miss.",
      },
      {
        heading: "2. Why boosted trees beat our 64-32 neural MLP out of sample",
        body: "Across 40 training races (~40,000 clean laps), tabular motorsport signals contain hard step changes (DRS opens below 1.000s; wet tyres cross over above a moisture threshold). Axis-aligned decision trees isolate those discontinuities naturally without over-smoothing. On unseen 2025 and 2026 holdouts, ML-1 GBDT beat our 64-32 ReLU MLP cleanly (2025 MAE 0.379s vs 0.395s; 2026 MAE 0.606s vs 0.644s), so the MLP stays rejected.",
      },
      {
        heading: "3. Conformal uncertainty guarantees real-world coverage (OnlineACI & CQR)",
        body: "Standard Gaussian intervals break whenever the weather shifts or 2026 regulations reset car behavior. Online Adaptive Conformal Inference (OnlineACI) runs a simple closed-loop controller on every resolved lap: if an actual lap falls outside the 80% interval, widen the multiplier q; if it lands inside, tighten q slightly. Conformalized Quantile Regression (ML-6 CQR) goes one step further by fitting asymmetric 10th and 90th quantile trees directly, slashing 80% Winkler interval score from 2.191s to 2.021s on unseen 2025 and 4.050s to 3.835s on unseen 2026.",
      },
    ],
    equationTitle: "Hybrid residual forecast and OnlineACI feedback law",
    equationLines:
      "Forecast:   y_hat(t+h) = y_Kalman(t+h) + f_GBDT(x_t)\nOnlineACI:  q_(t+1)    = clip( q_t + (gamma / h) * (miss_t - alpha), 0.55, 3.5 )\nCQR (ML-6): C_t        = [ y_Kalman + q_0.10(x_t) - m_t,  y_Kalman + q_0.90(x_t) + m_t ]",
    symbolLegend: [
      { sym: "f_GBDT(x_t)", meaning: "Shallow boosted-tree correction to the Kalman baseline." },
      { sym: "alpha", meaning: "Target miscoverage rate (0.20 targets 80% empirical coverage)." },
      {
        sym: "miss_t",
        meaning: "1 if the resolved lap fell outside the forecast band, 0 if inside.",
      },
      {
        sym: "Winkler80",
        meaning: "Proper interval score penalizing both wide bands and missed laps.",
      },
    ],
    verdict:
      "Play with alpha and adaptation speed gamma in the lab on the right using real ex-ante h=5 race forecasts. Notice how gamma = 0 freezes the band and loses coverage during pace shifts, while positive gamma tracks the 80% target automatically.",
  },
  {
    id: "survival-cliff",
    num: "04",
    shortTitle: "Survival & hazards",
    title:
      "Right-censoring and survival analysis: why ML works on tyre cliffs yet fails on Safety Cars",
    subtitle:
      "The exact same statistical framework explains why gradient boosting won on thermal tyre cliffs (ML-5) and lost on Safety Cars (ML-4).",
    puzzle:
      "Suppose you want to predict when Soft tyres hit a thermal cliff (+0.65s pace drop). Most drivers pit BEFORE their tyres ever collapse. If you only train on drivers who actually hit the cliff, your model suffers severe selection bias because the healthiest long stints were censored by pit stops.",
    steps: [
      {
        heading: "1. Right-censoring and the person-lap risk set",
        body: "Survival analysis solves censoring by asking a cleaner lap-by-lap question: given that this car has NOT hit the cliff yet up to Lap t, what is the conditional probability h(t | x) that it hits the cliff within the next 3 laps? Every clean lap prior to a pit stop stays in the risk set as a valid survival observation (y = 0), while a car that already dropped off is removed so you never double-count an old cliff.",
      },
      {
        heading: "2. From per-lap hazard h(t) to cumulative survival S(t)",
        body: "Surviving to Lap 20 without a tyre cliff means surviving Lap 1, AND surviving Lap 2, AND surviving every lap up to 20. Multiplying (1 - h(u)) across laps produces the monotonically decreasing survival curve S(t). The lap where S(t) crosses 50% is the median cliff life of that compound.",
      },
      {
        heading: "3. Signal-to-noise decides whether ML beats classical statistics",
        body: "A tyre cliff has physical precursors: sector 2 and sector 3 drift upward, rear traction fades, and M1 residuals turn positive before total collapse. On 86 Grand Prix, CLIFF-GBDT beat classical logistic survival DS0 on both unseen 2025 (PR-AUC 0.537 vs 0.491) and unseen 2026 (0.562 vs 0.522). Safety Cars are the opposite: a barrier crash on Lap 31 leaves almost no lap-time precursor on Lap 30. Gradient-boosted trees overfit training quirks and degraded LogLoss in both future seasons, so our classical regularized circuit prior (SCB1) stayed in production.",
      },
    ],
    equationTitle: "Discrete-time survival hazard and cumulative survival",
    equationLines:
      "Hazard:    h(t | x_t) = P( Cliff in [t+1, t+3]  |  Survived through t, x_t )\nSurvival:  S(t)       = Product_(u=1..t) [ 1 - h(u | x_u) ]",
    symbolLegend: [
      {
        sym: "h(t | x)",
        meaning: "Instantaneous conditional probability of cliff onset in the next 3 laps.",
      },
      {
        sym: "S(t)",
        meaning: "Probability a tyre survives to stint lap t without losing >= 0.65s.",
      },
      {
        sym: "PR-AUC",
        meaning: "Precision-Recall area, critical when rare events occur < 15% of laps.",
      },
      {
        sym: "LogLoss",
        meaning: "Strictly proper scoring rule that heavily punishes overconfident misses.",
      },
    ],
    verdict:
      "A credible ML engineer knows when NOT to ship ML. Proper out-of-sample scoring proved ML-5 CLIFF-GBDT adds real lift while ML-4 Safety Car trees destroy calibration.",
  },
  {
    id: "game-theory-crn",
    num: "05",
    shortTitle: "CRN & Nash games",
    title: "Parallel universes and pit-wall chess: Common Random Numbers, Stackelberg, and Nash",
    subtitle:
      "How variance reduction lets 200 simulated races beat 10,000 naive runs, and why pit strategy is a coupled two-player game.",
    puzzle:
      "You want to know whether boxing on Lap 13 beats boxing on Lap 15. If you run 200 independent Monte Carlo races for Lap 13 and 200 fresh random races for Lap 15, one batch might randomly draw two extra Safety Cars, creating a +/- 3 point swing that completely buries a real +0.4 point undercut advantage.",
    steps: [
      {
        heading: "1. Common Random Numbers (CRN) couple parallel universes",
        body: "For any two random payoffs X and Y, Var(X - Y) = Var(X) + Var(Y) - 2 Cov(X, Y). By feeding the EXACT SAME pre-sampled random stream of Safety Cars, lap-time noise, pit-stop jitter, and rival pit decisions into both Lap 13 and Lap 15, Cov(X, Y) approaches 1. Random weather and incident noise cancels cleanly, exposing the true strategy delta in milliseconds.",
      },
      {
        heading: "2. Why single-car optimization gets ambushed by an undercut",
        body: "Optimizing your car while assuming the rival behind follows an average static pit probability misses strategic reaction. If P2 boxes on Lap 13 onto fresh tyres and gains 1.6 seconds on their out-lap, P1 staying out on Lap 14 loses track position permanently. Pit calls form a coupled payoff bimatrix U_ego(i, j) and U_rival(i, j).",
      },
      {
        heading: "3. Sequential Stackelberg vs Mixed-Strategy Nash vs Teammate Split",
        body: "Because pit lane entry happens lap by lap, whoever pits first acts as a Stackelberg leader: the rival sees you dive into the pit lane and plays their best response on the following lap. When neither car has a pure dominant move, Iterative Regret Matching finds the Mixed-Strategy Nash Equilibrium weights. When both cars drive for the SAME constructor, our solver maximizes U_ego + U_rival instead, automatically discovering split strategies that avoid double-stacking.",
      },
    ],
    equationTitle: "CRN variance collapse, Stackelberg, and Regret Matching",
    equationLines:
      "CRN Variance:   Var(U_13 - U_15) = Var(U_13) + Var(U_15) - 2 Cov(U_13, U_15)\nStackelberg:    i* = argmax_i  U_ego( i,  argmax_j U_rival(i, j) )\nRegret Match:   p_(t+1)(a) = max(0, R_t(a)) / Sum_b max(0, R_t(b))",
    symbolLegend: [
      {
        sym: "Cov(U_13, U_15)",
        meaning: "High positive covariance created by reusing identical random draws.",
      },
      {
        sym: "argmax_j U_rival",
        meaning: "Rival's rational best-response pit lap after seeing your choice i.",
      },
      { sym: "R_t(a)", meaning: "Cumulative counterfactual regret of not having played action a." },
      {
        sym: "U_ego + U_rival",
        meaning: "Constructor-points objective used to coordinate two teammates.",
      },
    ],
    verdict:
      "Try sliding Midfield Rejoin Traffic Cost up from 0.2s to 1.6s in the lab on the right. Watch the undercut advantage flip into an overcut equilibrium where staying out beats boxing early.",
  },
  {
    id: "quali-econometrics",
    num: "06",
    shortTitle: "Qualifying econometrics",
    title:
      "Survivorship bias on Saturday: within-driver fixed effects and clean-air release geometry",
    subtitle:
      "Why pooling Q1, Q2, and Q3 lap times exaggerates track evolution, and how ring-phase kinematics find clean air among 15 rivals.",
    puzzle:
      "At Bahrain Qualifying, the median Q1 lap is 1:31.92 and the median Q3 lap is 1:30.84, a 1.08-second jump. Did the track surface really grip up by 1.1 seconds? Not entirely: the five slowest cars were eliminated after Q1 and five more after Q2, leaving only the fastest chassis on track in Q3.",
    steps: [
      {
        heading: "1. Within-driver first-differencing kills survivorship bias",
        body: "This is a classic panel econometrics problem. Each car has an unobserved fixed speed effect alpha_i. If you subtract Driver i's first clean push lap (filtered within 103% of session best to drop aborted/cool-down laps) from Driver i's later push laps, alpha_i cancels out algebraically. Fitting robust Huber regression to those within-driver differences isolates pure track rubbering-in grip.",
      },
      {
        heading: "2. Why we drop track temperature inside a single 60-minute session",
        body: "At sunset sessions like Bahrain, track temperature falls almost linearly with clock time. Putting both elapsed_min and track_temp into a 1-session regression causes multicollinearity: coefficients swing wildly and blow up out-of-sample Q3 error. Fitting regularized Huber slope on elapsed time alone cuts unseen Q3 holdout RMSE by 44% at Sakhir (0.583s vs naive 1.047s) and 63% at Silverstone (0.341s vs 0.910s).",
      },
      {
        heading: "3. Spatial-temporal ring-phase traffic projection",
        body: "Waiting until the final 90 seconds of Q3 maximizes rubber grip, unless you catch a slow cool-down car at Turn 10. Representing the closed GPS loop as a circle phi in [0, 1), we project every active rival's out-lap (1.20x ref lap) and push-lap phase forward across 6 checkpoints per candidate garage-release second to balance dirty-air wake loss against grip gain.",
      },
    ],
    equationTitle: "Within-driver fixed-effects evolution and circular gap",
    equationLines:
      "First difference:  y_(i,t2) - y_(i,t1) = beta_evo * (t2 - t1) + (eps_2 - eps_1)\nCircular gap:      gap_ahead(t)        = ((phi_rival(t) - phi_ego(t)) mod 1) * T_ref",
    symbolLegend: [
      {
        sym: "beta_evo",
        meaning: "Pure track evolution grip gain in seconds per minute (negative = faster).",
      },
      {
        sym: "103% filter",
        meaning: "Drops cool-down and aborted laps that would corrupt the Huber slope.",
      },
      { sym: "phi(t)", meaning: "Normalized lap phase around the closed GPS loop in [0, 1)." },
      {
        sym: "T_ref",
        meaning: "Reference flying-lap duration converting phase gap into seconds ahead.",
      },
    ],
    verdict:
      "Raise the Required Clean-Air Gap slider on the right to see how strict pit-wall spacing rules narrow a 120-second Q3 run window down to one or two viable release seconds.",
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
  const [survCompound, setSurvCompound] = createSignal<"SOFT" | "MEDIUM" | "HARD">("SOFT");
  const [survTemp, setSurvTemp] = createSignal(34);
  const [survDeg, setSurvDeg] = createSignal(0.11);

  // Interactive Lab 5: 2x2 Nash Undercut Game
  const [pitLossS, setPitLossS] = createSignal(22.0);
  const [undercutGainS, setUndercutGainS] = createSignal(1.5);
  const [trafficCostS, setTrafficCostS] = createSignal(0.4);

  // Interactive Lab 6: Qualifying Gap Threshold
  const [gapThresholdS, setGapThresholdS] = createSignal(3.0);

  const chapter = createMemo(() => CHAPTERS.find((c) => c.id === props.activeTopic) ?? CHAPTERS[0]);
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
      if (!prev || (pt.compound === prev.compound && pt.target_lap - prev.target_lap <= 2)) {
        current.push(pt);
      } else {
        stints.push(current);
        current = [pt];
      }
    }
    if (current.length > 0) stints.push(current);
    const best = stints.reduce((a, b) => (b.length > a.length ? b : a), stints[0]);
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

  const signalPoints = createMemo<SignalPoint[]>(() => activeStintMeta().points);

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
      return scored.map((pt) => ({ lap: pt.target_lap, lapS: pt.actual_lap_s }));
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
    evaluateTrafficGapWindow(props.qualiBundle?.release_window.slots ?? [], gapThresholdS()),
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
              {...stylex.attrs(s.chapBtn, props.activeTopic === ch.id && s.chapBtnActive)}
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
            <p {...stylex.attrs(s.essaySubtitle)} style={{ "margin-top": "12px" }}>
              {chapter().subtitle}
            </p>
          </div>

          <div {...stylex.attrs(s.puzzleCallout)}>
            <span {...stylex.attrs(s.puzzleTag)}>THE SUNDAY PUZZLE</span>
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

          <section {...stylex.attrs(s.equationCard)} aria-label="Mathematical formulation">
            <strong style={{ "font-family": "var(--font-display)", "font-size": "15px" }}>
              {chapter().equationTitle}
            </strong>
            <pre {...stylex.attrs(s.eqPre)}>{chapter().equationLines}</pre>
            <div {...stylex.attrs(s.symGrid)}>
              <For each={chapter().symbolLegend}>
                {(item) => (
                  <div {...stylex.attrs(s.symRow)}>
                    <code style={{ color: "#f5f6f8", "font-weight": "600" }}>{item.sym}</code> —{" "}
                    {item.meaning}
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
              ← Previous chapter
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
              Next chapter →
            </button>
          </div>
        </article>

        {/* Sticky Interactive Workbench Paired 1:1 with Active Chapter */}
        <aside {...stylex.attrs(s.labCol)} aria-label="Interactive proof workbench">
          <Show when={props.activeTopic === "signal-causality"}>
            <div>
              <h2 {...stylex.attrs(s.labTitle)}>Live lab: peel away fuel burn and spikes</h2>
              <p {...stylex.attrs(s.labSub)}>
                Toggle fuel normalization and anomaly masking on real {props.bundle?.year ?? 2025}{" "}
                {props.bundle?.circuit ?? "Sakhir"} laps. Watch the regression slope flip when fuel
                confounding is removed.
              </p>
            </div>
            <div {...stylex.attrs(s.controlsStack)}>
              <div {...stylex.attrs(s.toggleRow)}>
                <button
                  type="button"
                  id="lab1-toggle-anomalies"
                  {...stylex.attrs(s.toggleBtn, excludeAnomalies() && s.toggleBtnOn)}
                  onClick={() => setExcludeAnomalies((v) => !v)}
                >
                  {excludeAnomalies() ? "Mask SC/Pit Spike: ON" : "Mask SC/Pit Spike: OFF"}
                </button>
                <button
                  type="button"
                  id="lab1-toggle-fuel"
                  {...stylex.attrs(s.toggleBtn, applyFuel() && s.toggleBtnOn)}
                  onClick={() => setApplyFuel((v) => !v)}
                >
                  {applyFuel() ? "Fuel Burn (-0.06s/L): ON" : "Fuel Burn (-0.06s/L): OFF"}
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
                <div {...stylex.attrs(s.kpiVal)}>{(lab1Res().rSquared * 100).toFixed(1)}%</div>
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
              <rect x="28" y="10" width="496" height="170" fill="rgba(255,255,255,0.03)" rx="6" />
              {(() => {
                const pts = lab1Res().usedPoints;
                if (pts.length < 2) return null;
                const minX = Math.min(...pts.map((p) => p.lap));
                const maxX = Math.max(...pts.map((p) => p.lap), minX + 1);
                const minY = Math.min(...pts.map((p) => p.y)) - 0.4;
                const maxY = Math.max(...pts.map((p) => p.y)) + 0.4;
                const sx = (x: number) => 42 + ((x - minX) / (maxX - minX)) * 468;
                const sy = (y: number) => 170 - ((y - minY) / Math.max(maxY - minY, 0.2)) * 148;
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
                      {(pt) => <circle cx={sx(pt.lap)} cy={sy(pt.y)} r="4" fill="#38bdf8" />}
                    </For>
                  </>
                );
              })()}
              <text x="34" y="198" fill="#9298a6" font-size="10.5" font-family="monospace">
                {activeStintMeta().compound} stint (L{signalPoints()[0]?.lap ?? 1}–L
                {signalPoints()[signalPoints().length - 1]?.lap ?? 18}) · Papaya = fitted wear slope
              </text>
            </svg>
          </Show>

          <Show when={props.activeTopic === "kalman-state"}>
            <div>
              <h2 {...stylex.attrs(s.labTitle)}>Live lab: tune Kalman R, Q, and lambda</h2>
              <p {...stylex.attrs(s.labSub)}>
                Push observation noise R high to make the filter skeptical of single-lap spikes, or
                lower forgetting lambda to adapt faster to sudden tyre drop-offs.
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
                  steps.reduce((acc, st) => acc + st.innovationS * st.innovationS, 0) /
                    steps.length,
                );
                const minX = steps[0].lap;
                const maxX = Math.max(steps[steps.length - 1].lap, minX + 1);
                const allY = steps.flatMap((st) => [st.observedS, st.posteriorPaceS]);
                const minY = Math.min(...allY) - 0.3;
                const maxY = Math.max(...allY) + 0.3;
                const sx = (x: number) => 40 + ((x - minX) / (maxX - minX)) * 472;
                const sy = (y: number) => 170 - ((y - minY) / Math.max(maxY - minY, 0.2)) * 148;
                const line = steps
                  .map((st) => `${sx(st.lap).toFixed(1)},${sy(st.posteriorPaceS).toFixed(1)}`)
                  .join(" ");
                return (
                  <>
                    <div {...stylex.attrs(s.kpiStrip)}>
                      <div>
                        <div {...stylex.attrs(s.kpiLbl)}>1-step RMSE</div>
                        <div {...stylex.attrs(s.kpiVal)}>{rmse.toFixed(3)} s</div>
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
                        <div {...stylex.attrs(s.kpiVal)}>±{last.bandHalfWidthS.toFixed(2)} s</div>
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
                      <polyline fill="none" stroke="#00d084" stroke-width="2.4" points={line} />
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
                      <text x="34" y="198" fill="#9298a6" font-size="10.5" font-family="monospace">
                        White = observed laps · Emerald = recursive Kalman posterior
                      </text>
                    </svg>
                  </>
                );
              })()}
            </Show>
          </Show>

          <Show when={props.activeTopic === "conformal-pace"}>
            <div>
              <h2 {...stylex.attrs(s.labTitle)}>Live lab: OnlineACI coverage vs sharpness</h2>
              <p {...stylex.attrs(s.labSub)}>
                Replay delayed-feedback OnlineACI on real 5-lap-ahead forecasts. Compare static
                intervals (gamma = 0) against adaptive conformal calibration.
              </p>
            </div>
            <div {...stylex.attrs(s.controlsStack)}>
              <label {...stylex.attrs(s.sliderLbl)}>
                <span>
                  Target coverage: {((1 - aciAlpha()) * 100).toFixed(0)}% (alpha ={" "}
                  {aciAlpha().toFixed(2)})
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
                <div {...stylex.attrs(s.kpiVal)}>{lab3Res().meanWidthS.toFixed(2)} s</div>
              </div>
              <div>
                <div {...stylex.attrs(s.kpiLbl)}>Winkler score</div>
                <div {...stylex.attrs(s.kpiVal)}>{lab3Res().meanWinklerS.toFixed(2)} s</div>
              </div>
              <div>
                <div {...stylex.attrs(s.kpiLbl)}>Final q_T</div>
                <div {...stylex.attrs(s.kpiVal)}>{lab3Res().finalQ.toFixed(2)}x</div>
              </div>
            </div>
          </Show>

          <Show when={props.activeTopic === "survival-cliff"}>
            <div>
              <h2 {...stylex.attrs(s.labTitle)}>Live lab: tyre cliff survival curve S(t)</h2>
              <p {...stylex.attrs(s.labSub)}>
                Switch compounds and asphalt heat to watch how per-lap hazard h(t) compounds into
                cumulative survival probability S(t) across a 36-lap stint.
              </p>
            </div>
            <div {...stylex.attrs(s.controlsStack)}>
              <div {...stylex.attrs(s.toggleRow)}>
                <For each={["SOFT", "MEDIUM", "HARD"] as const}>
                  {(c) => (
                    <button
                      type="button"
                      {...stylex.attrs(s.toggleBtn, survCompound() === c && s.toggleBtnOn)}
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
                <div {...stylex.attrs(s.kpiLbl)}>Median cliff lap (S=50%)</div>
                <div {...stylex.attrs(s.kpiVal)}>Lap {lab4Res().medianCliffLap}</div>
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
              <rect x="28" y="10" width="496" height="155" fill="rgba(255,255,255,0.03)" rx="6" />
              <line x1="28" y1="88" x2="524" y2="88" stroke="#2d3242" stroke-dasharray="4 4" />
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
              <text x="34" y="185" fill="#9298a6" font-size="10.5" font-family="monospace">
                Emerald = survival S(t) · Crimson dashed = hazard h(t) · Midline = 50%
              </text>
            </svg>
          </Show>

          <Show when={props.activeTopic === "game-theory-crn"}>
            <div>
              <h2 {...stylex.attrs(s.labTitle)}>Live lab: 2x2 undercut vs overcut game</h2>
              <p {...stylex.attrs(s.labSub)}>
                Adjust pit loss, fresh-tyre pace gain, and midfield traffic to see when the
                equilibrium flips from aggressive undercut to patient overcut.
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
                <span>Fresh-tyre undercut gain: +{undercutGainS().toFixed(1)} s/L</span>
                <input
                  type="range"
                  min="0.4"
                  max="2.5"
                  step="0.1"
                  value={String(undercutGainS())}
                  onInput={(e) => setUndercutGainS(Number(e.currentTarget.value))}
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
                  onInput={(e) => setTrafficCostS(Number(e.currentTarget.value))}
                />
              </label>
            </div>
            <div {...stylex.attrs(s.kpiStrip)}>
              <div>
                <div {...stylex.attrs(s.kpiLbl)}>Equilibrium</div>
                <div {...stylex.attrs(s.kpiVal)}>{lab5Res().equilibriumType}</div>
              </div>
              <div>
                <div {...stylex.attrs(s.kpiLbl)}>Nash Box %</div>
                <div {...stylex.attrs(s.kpiVal)}>
                  P1 {(lab5Res().nashP1BoxProb * 100).toFixed(0)}% · P2{" "}
                  {(lab5Res().nashP2BoxProb * 100).toFixed(0)}%
                </div>
              </div>
              <div>
                <div {...stylex.attrs(s.kpiLbl)}>Stackelberg Sequential Call</div>
                <div {...stylex.attrs(s.kpiVal)}>
                  {lab5Res().stackelbergP1Action} → {lab5Res().stackelbergP2Response}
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
                    {lab5Res().p1Payoffs[0][0].toFixed(2)} / {lab5Res().p2Payoffs[0][0].toFixed(2)}
                  </td>
                  <td {...stylex.attrs(s.td)}>
                    {lab5Res().p1Payoffs[0][1].toFixed(2)} / {lab5Res().p2Payoffs[0][1].toFixed(2)}
                  </td>
                </tr>
                <tr>
                  <th {...stylex.attrs(s.th)}>P1 Stay Out</th>
                  <td {...stylex.attrs(s.td)}>
                    {lab5Res().p1Payoffs[1][0].toFixed(2)} / {lab5Res().p2Payoffs[1][0].toFixed(2)}
                  </td>
                  <td {...stylex.attrs(s.td)}>
                    {lab5Res().p1Payoffs[1][1].toFixed(2)} / {lab5Res().p2Payoffs[1][1].toFixed(2)}
                  </td>
                </tr>
              </tbody>
            </table>
            <p {...stylex.attrs(s.labSub)}>{lab5Res().explanation}</p>
          </Show>

          <Show when={props.activeTopic === "quali-econometrics"}>
            <div>
              <h2 {...stylex.attrs(s.labTitle)}>Live lab: clean-air spacing vs release slots</h2>
              <p {...stylex.attrs(s.labSub)}>
                Tighten the minimum gap required ahead of your car in Q3 and see how quickly traffic
                closes the garage release window.
              </p>
            </div>
            <label {...stylex.attrs(s.sliderLbl)}>
              <span>Required clean-air gap ahead: {gapThresholdS().toFixed(2)}s</span>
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
