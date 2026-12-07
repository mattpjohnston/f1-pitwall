import * as stylex from "@stylexjs/stylex";

// Night Circuit Slate (Dark) as base StyleX tokens
export const tokens = stylex.defineVars({
  bgCanvas: "#0c1016",
  bgSurface: "#131922",
  bgElevated: "#1b2330",
  bgPanel: "#0f141d",
  textPrimary: "#f1f4f8",
  textMuted: "#9aa5b6",
  textSubtle: "#738096",
  borderSubtle: "#222c3c",
  borderStrong: "#38465d",
  accentRed: "#f87171",
  accentPapaya: "#fb923c",
  accentCyan: "#2dd4bf",
  accentBlue: "#60a5fa",
  accentAmber: "#fbbf24",
  accentGreen: "#34d399",
  wallScoredBorder: "#f87171",
  wallScoredBg: "rgba(248, 113, 113, 0.08)",
  wallSimBorder: "#60a5fa",
  wallSimBg: "rgba(96, 165, 250, 0.09)",
});

// Warm Paddock Paper (Light default for editorial study & daylight telemetry legibility)
export const lightTheme = stylex.createTheme(tokens, {
  bgCanvas: "#f4f2ec",
  bgSurface: "#ffffff",
  bgElevated: "#eae7df",
  bgPanel: "#faf8f4",
  textPrimary: "#11161f",
  textMuted: "#4c5566",
  textSubtle: "#687385",
  borderSubtle: "#d7d2c6",
  borderStrong: "#b8b2a3",
  accentRed: "#b91c1c",
  accentPapaya: "#c25900",
  accentCyan: "#0f766e",
  accentBlue: "#1d4ed8",
  accentAmber: "#b45309",
  accentGreen: "#15803d",
  wallScoredBorder: "#b91c1c",
  wallScoredBg: "rgba(185, 28, 28, 0.05)",
  wallSimBorder: "#1d4ed8",
  wallSimBg: "rgba(29, 78, 216, 0.055)",
});
