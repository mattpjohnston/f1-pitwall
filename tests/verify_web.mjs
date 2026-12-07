import { spawn } from "node:child_process";
import fs, { mkdirSync } from "node:fs";
import { createRequire } from "node:module";
import os from "node:os";
import path from "node:path";
import process from "node:process";

const require = createRequire(import.meta.url);

function loadPlaywright() {
  const candidates = [process.env.PLAYWRIGHT_CORE_PATH, "playwright", "playwright-core"].filter(
    Boolean,
  );
  for (const mod of candidates) {
    try {
      return require(mod);
    } catch {
      // try next
    }
  }
  const cacheLinks = path.join(os.homedir(), "Library", "Caches", "ms-playwright", ".links");
  if (fs.existsSync(cacheLinks)) {
    for (const entry of fs.readdirSync(cacheLinks)) {
      const target = fs.readFileSync(path.join(cacheLinks, entry), "utf8").trim();
      if (target && fs.existsSync(target)) {
        return require(target);
      }
    }
  }
  throw new Error("Playwright not found.");
}

const { chromium } = loadPlaywright();

const REPO_ROOT = path.resolve(import.meta.dirname, "..");
const SHOT_DIR =
  process.env.SHOT_DIR ||
  "/Users/matt/.gemini/antigravity-cli/brain/349af5bd-b927-4f7e-b449-619d34b268f0";
mkdirSync(SHOT_DIR, { recursive: true });

const PORT = 4319;
const BASE_URL = `http://127.0.0.1:${PORT}`;

const server = spawn(
  "pnpm",
  ["exec", "vite", "preview", "--host", "127.0.0.1", "--port", String(PORT), "--strictPort"],
  {
    cwd: path.join(REPO_ROOT, "web"),
    stdio: ["ignore", "pipe", "pipe"],
  },
);

async function waitForServer(url, timeoutMs = 20000) {
  const start = Date.now();
  while (Date.now() - start < timeoutMs) {
    try {
      const r = await fetch(url);
      if (r.ok) return;
    } catch {
      // retry
    }
    await new Promise((res) => setTimeout(res, 250));
  }
  throw new Error(`Preview server failed to respond at ${url}`);
}

try {
  await waitForServer(BASE_URL);
  const browser = await chromium.launch({ headless: true });
  const page = await browser.newPage({ viewport: { width: 1440, height: 900 } });

  const errors = [];
  const TECH_STACK_LEAK_RE =
    /\b(Rust|WASM|WebAssembly|WebGPU|WebGL|Three\.js|Litestar|PyO3|f1_core_sim|f1-core)\b/i;

  const checkNoTechLeaks = async (label) => {
    const text = await page.evaluate(() => document.body.innerText);
    const hit = text.match(TECH_STACK_LEAK_RE);
    if (hit) errors.push(`TECH_LEAK on ${label}: "${hit[0]}"`);
  };

  page.on("pageerror", (err) => errors.push(`PAGEERROR: ${err.message}`));
  page.on("console", (msg) => {
    if (msg.type() === "error") errors.push(`CONSOLE_ERROR: ${msg.text()}`);
  });

  // 1. Race Strategy (default dark Pit Wall + 3D CAD Circuit + Sim20 + Nash Duel)
  await page.goto(BASE_URL, { waitUntil: "networkidle" });
  await page.waitForSelector('[data-stage-ready="true"]', { timeout: 15000 });
  await page.waitForSelector("#nash-run-btn", { timeout: 10000 });
  await page.waitForFunction(
    () =>
      document.body.innerText.includes("SOLVED IN") &&
      document.body.innerText.toUpperCase().includes("STACKELBERG"),
    { timeout: 15000 },
  );
  await checkNoTechLeaks("Race Strategy");
  await page.waitForTimeout(800);
  await page.screenshot({ path: path.join(SHOT_DIR, "pitwall-01-race-strategy.png") });

  // Scroll to Nash Payoff Matrix & WASM sandbox
  await page.locator("#nash-run-btn").scrollIntoViewIfNeeded();
  await page.waitForTimeout(400);
  await page.screenshot({ path: path.join(SHOT_DIR, "pitwall-02-nash-solver.png") });

  // 2. Qualifying Wall (3D traffic bubbles + clean-air heatmap + track evolution + cutoffs)
  await page.locator("#tab-qualifying").click();
  await page.waitForFunction(() => document.body.innerText.includes("Clean-Air Garage Release Window"), {
    timeout: 10000,
  });
  await checkNoTechLeaks("Qualifying Wall");
  await page.waitForTimeout(700);
  await page.screenshot({ path: path.join(SHOT_DIR, "pitwall-03-qualifying.png") });

  // 3. 20Hz Telemetry (3D mini-sector rails + Speed/Throttle/Brake/dt + Corners)
  await page.locator("#tab-telemetry").click();
  await page.waitForFunction(
    () => document.body.innerText.includes("20Hz car telemetry and corner braking diagnostics"),
    { timeout: 10000 },
  );
  await checkNoTechLeaks("20Hz Telemetry");
  await page.waitForTimeout(700);
  await page.screenshot({ path: path.join(SHOT_DIR, "pitwall-04-telemetry.png") });

  // 4. Model Lab (86 GP) — verify promoted & rejected gates render cleanly
  await page.locator("#tab-models").click();
  await page.waitForFunction(
    () =>
      document.body.innerText.includes("CLIFF-GBDT") &&
      document.body.innerText.includes("CQR") &&
      document.body.innerText.includes("NEGATIVE_REJECTED"),
    { timeout: 10000 },
  );
  await checkNoTechLeaks("Model Lab");
  await page.waitForTimeout(500);
  await page.screenshot({ path: path.join(SHOT_DIR, "pitwall-05-model-lab.png") });

  // 5. Live & Copilot — execute a tool-calling query and verify receipt renders
  await page.locator("#tab-copilot").click();
  await page.waitForSelector("#copilot-submit", { timeout: 10000 });
  await page.locator("#copilot-submit").click();
  await page.waitForSelector("#copilot-response", { timeout: 10000 });
  await checkNoTechLeaks("Live & Copilot");
  await page.waitForTimeout(400);
  await page.screenshot({ path: path.join(SHOT_DIR, "pitwall-06-live-copilot.png") });

  // 6. First-Principles DS/ML Companion — verify interactive labs across modules
  await page.locator("#tab-companion").click();
  await page.waitForSelector("#lab1-toggle-fuel", { timeout: 10000 });
  await checkNoTechLeaks("Companion Module 01");
  await page.locator("#lab1-toggle-fuel").click();
  await page.locator("#companion-topic-game-theory-crn").click();
  await page.waitForFunction(
    () => document.body.innerText.toUpperCase().includes("STACKELBERG SEQUENTIAL CALL"),
    { timeout: 10000 },
  );
  await checkNoTechLeaks("Companion Module 05");
  await page.waitForTimeout(400);
  await page.screenshot({ path: path.join(SHOT_DIR, "pitwall-07-companion-lab.png") });

  await browser.close();

  if (errors.length > 0) {
    console.error(JSON.stringify({ ok: false, errors }, null, 2));
    process.exit(1);
  }
  console.log(JSON.stringify({ ok: true, screenshots: 7, errors: [] }));
} finally {
  server.kill("SIGTERM");
}
