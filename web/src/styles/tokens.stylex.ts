import * as stylex from "@stylexjs/stylex";

// Monocoque Void Carbon (Dark default: crisp motorsport telemetry & editorial contrast)
export const tokens = stylex.defineVars({
  bgCanvas: "#050507",
  bgSurface: "#0b0c10",
  bgElevated: "#12141b",
  bgPanel: "#08090d",
  textPrimary: "#f5f6f8",
  textMuted: "#9298a6",
  textSubtle: "#626877",
  borderSubtle: "#1b1e28",
  borderStrong: "#2d3242",
  accentRed: "#ff2e4c",
  accentPapaya: "#ff4d00",
  accentCyan: "#00d084",
  accentBlue: "#38bdf8",
  accentAmber: "#f5a623",
  accentGreen: "#00d084",
  wallScoredBorder: "#ff4d00",
  wallScoredBg: "rgba(255, 77, 0, 0.08)",
  wallSimBorder: "#38bdf8",
  wallSimBg: "rgba(56, 189, 248, 0.09)",
});

// Architectural Daylight Monocoque (High-contrast drafting paper theme)
export const lightTheme = stylex.createTheme(tokens, {
  bgCanvas: "#f6f6f3",
  bgSurface: "#ffffff",
  bgElevated: "#ecece7",
  bgPanel: "#fafaf7",
  textPrimary: "#0a0b0e",
  textMuted: "#4a505e",
  textSubtle: "#717888",
  borderSubtle: "#dfdfd7",
  borderStrong: "#c2c2b8",
  accentRed: "#c81e38",
  accentPapaya: "#d93d00",
  accentCyan: "#058a59",
  accentBlue: "#0369a1",
  accentAmber: "#b45309",
  accentGreen: "#058a59",
  wallScoredBorder: "#d93d00",
  wallScoredBg: "rgba(217, 61, 0, 0.06)",
  wallSimBorder: "#0369a1",
  wallSimBg: "rgba(3, 105, 161, 0.06)",
});
