import { createSignal } from "solid-js";

const STORAGE_KEY = "f1-pitwall-color-scheme";

// Dark Telemetry Slate is the default pit-wall workstation scheme.
const [isLightTheme, setIsLightTheme] = createSignal(false);

function applyDomTheme(light: boolean): void {
  if (typeof document === "undefined") return;
  const literal = light ? "light" : "dark";
  document.documentElement.dataset.theme = literal;
  document.documentElement.style.colorScheme = literal;
  const meta = document.querySelector<HTMLMetaElement>(
    'meta[name="color-scheme"]',
  );
  if (meta) meta.content = literal === "dark" ? "dark light" : "light dark";
}

export function initTheme(): void {
  if (typeof window === "undefined") return;
  let stored: string | null = null;
  try {
    stored = localStorage.getItem(STORAGE_KEY);
  } catch {
    stored = null;
  }
  const light = stored === "light";
  setIsLightTheme(light);
  applyDomTheme(light);
}

export function toggleTheme(): void {
  const nextLight = !isLightTheme();
  setIsLightTheme(nextLight);
  try {
    localStorage.setItem(STORAGE_KEY, nextLight ? "light" : "dark");
  } catch {
    // Ignore storage quota blocks
  }
  applyDomTheme(nextLight);
}

export { isLightTheme };
