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
  const linkDirs = [
    path.join(os.homedir(), "Library", "Caches", "ms-playwright", ".links"),
    path.join(os.homedir(), ".cache", "ms-playwright", ".links"),
  ];
  for (const cacheLinks of linkDirs) {
    if (!fs.existsSync(cacheLinks)) continue;
    for (const entry of fs.readdirSync(cacheLinks)) {
      const target = fs.readFileSync(path.join(cacheLinks, entry), "utf8").trim();
      if (target && fs.existsSync(target)) {
        try {
          return require(target);
        } catch {
          // try next linked playwright installation
        }
      }
    }
  }
  throw new Error("Playwright not found.");
}

const { chromium } = loadPlaywright();

const REPO_ROOT = path.resolve(import.meta.dirname, "..");
const SHOT_DIR = process.env.SHOT_DIR || path.join(REPO_ROOT, "outputs", "screenshots");
mkdirSync(SHOT_DIR, { recursive: true });

const PORT = 4321;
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

  // 1. `/` Full-Viewport Pit Wall Hero (Broadcast View, Race Session)
  await page.goto(BASE_URL, { waitUntil: "networkidle" });
  await page.waitForSelector('[data-stage-ready="true"]', { timeout: 15000 });
  await page.waitForSelector("#decision-console", { timeout: 10000 });
  await page.waitForSelector("#radio-call-panel", { timeout: 10000 });
  await checkNoTechLeaks("Route / Broadcast Race");
  await page.waitForTimeout(800);
  await page.screenshot({ path: path.join(SHOT_DIR, "apex-01-pitwall-hero.png") });

  // Switch to Engineer view and test Decision Console + Nash solver
  await page.locator("#view-engineer-btn").click();
  await page.waitForSelector("#nash-run-btn", { timeout: 10000 });
  await page.waitForFunction(
    () =>
      document.body.innerText.includes("SOLVED IN") &&
      document.body.innerText.toUpperCase().includes("STACKELBERG"),
    undefined,
    { timeout: 15000 },
  );
  await page.locator("#decision-console").scrollIntoViewIfNeeded();
  await page.locator("#trigger-rival_boxes_now").click();
  await page.waitForFunction(
    () => document.querySelector("#radio-call-panel")?.textContent?.includes("Nash") ?? false,
    undefined,
    { timeout: 15000 },
  );
  await checkNoTechLeaks("Route / Engineer Console");
  await page.waitForTimeout(350);
  await page.screenshot({ path: path.join(SHOT_DIR, "apex-02-decision-console.png") });

  // Verify Race Trace, Pit-Exit Predictor, Strategy Workbench & Engineer Timing Board
  await page.locator("#race-trace-workbench").scrollIntoViewIfNeeded();
  await page.waitForSelector("#pit-exit-predictor", { timeout: 10000 });
  await page.locator("#trace-regime-vsc").click();
  await page.locator("#pit-exit-lap-slider").fill("3");
  await page.locator("#pit-exit-lap-slider").dispatchEvent("input");
  await page.waitForTimeout(250);
  await checkNoTechLeaks("Route / Engineer Race Trace");
  await page.screenshot({ path: path.join(SHOT_DIR, "apex-11-race-trace.png") });

  await page.locator("#strategy-workbench").scrollIntoViewIfNeeded();
  await page.waitForSelector("#tab-undercut-battles", { timeout: 10000 });
  await page.locator("#strategy-tab-contingency").click();
  await page.waitForSelector("#tab-contingency-tree", { timeout: 10000 });
  await page.waitForTimeout(200);
  await checkNoTechLeaks("Route / Engineer Contingency Tree");
  await page.screenshot({ path: path.join(SHOT_DIR, "apex-14-contingency-tree.png") });
  await page.locator("#strategy-tab-tyres").click();
  await page.waitForSelector("#tab-tyre-matrix", { timeout: 10000 });
  await checkNoTechLeaks("Route / Engineer Tyre Matrix");
  await page.screenshot({ path: path.join(SHOT_DIR, "apex-12-strategy-workbench.png") });
  await page.locator("#strategy-tab-planner").click();
  await page.waitForSelector("#tab-multi-car-planner", { timeout: 10000 });
  await page.locator("#strategy-tab-debrief").click();
  await page.waitForSelector("#tab-post-race-debrief", { timeout: 10000 });
  await checkNoTechLeaks("Route / Engineer Strategy Planner & Debrief");

  await page.locator("#engineer-timing-board").scrollIntoViewIfNeeded();
  const timingRows = await page.locator("#engineer-timing-board tbody tr").count();
  if (timingRows < 20) {
    errors.push(`ENGINEER_TIMING_ROWS: expected 20 drivers, got ${timingRows}`);
  }
  await checkNoTechLeaks("Route / Engineer Timing Board");
  await page.screenshot({ path: path.join(SHOT_DIR, "apex-13-timing-board.png") });

  // Verify during-race full 20-car Grand Prix winner & finish forecast
  await page.locator("#live-race-forecast").scrollIntoViewIfNeeded();
  await page.waitForSelector("#live-winner-headline", { timeout: 15000 });
  await page.waitForSelector("#live-win-timeline-svg", { timeout: 10000 });
  const liveRows = await page.locator("#live-forecast-table tbody tr").count();
  if (liveRows < 20) {
    errors.push(`LIVE_FORECAST_ROWS: expected 20 drivers in Engineer view, got ${liveRows}`);
  }
  await page.locator("#live-fc-sc-high").click();
  await page.waitForFunction(
    () =>
      !(document.querySelector("#live-race-forecast")?.textContent?.includes("updating...") ?? true),
    undefined,
    { timeout: 15000 },
  );
  await checkNoTechLeaks("Route / Live Full GP Forecast");
  await page.screenshot({ path: path.join(SHOT_DIR, "apex-10-live-gp-forecast.png") });

  // Verify real-time Safety Car Hawkes timing panel & live prior-SC toggle
  await page.locator("#sc-forecast-panel").scrollIntoViewIfNeeded();
  const scTextBefore = await page.locator("#sc-forecast-panel").innerText();
  await page.locator("#sc-prev-1").click();
  await page.waitForTimeout(250);
  const scTextAfter = await page.locator("#sc-forecast-panel").innerText();
  if (scTextBefore === scTextAfter) {
    errors.push("SC_FORECAST: clicking #sc-prev-1 did not update forecast readout");
  }
  await checkNoTechLeaks("Route / Safety Car Forecast");
  await page.screenshot({ path: path.join(SHOT_DIR, "apex-08-sc-forecast.png") });

  // Switch to Pre-race full GP simulation & verify 20-car forecast table
  await page.evaluate(() => window.scrollTo(0, 0));
  await page.locator("#session-prerace-btn").click();
  await page.waitForSelector("#prerace-desk", { timeout: 10000 });
  const preraceRows = await page.locator("#prerace-desk tbody tr").count();
  if (preraceRows < 20) {
    errors.push(`PRERACE_ROWS: expected 20 drivers, got ${preraceRows}`);
  }
  await checkNoTechLeaks("Route / Pre-race Simulation");
  await page.waitForTimeout(600);
  await page.screenshot({ path: path.join(SHOT_DIR, "apex-09-prerace.png") });

  // Switch to Free Practice session (FP2) & verify timing tower + long-run desk
  await page.evaluate(() => window.scrollTo(0, 0));
  await page.locator("#session-practice-btn").click();
  await page.waitForSelector("#practice-desk", { timeout: 10000 });
  await checkNoTechLeaks("Route / Practice FP2");
  await page.waitForTimeout(600);
  await page.screenshot({ path: path.join(SHOT_DIR, "apex-03-practice-fp2.png") });

  // Switch to Qualifying session inside Live, then verify Live Race Day clock mode
  await page.locator("#session-qualifying-btn").click();
  await page.waitForSelector("#qualifying-call-sheet", { timeout: 10000 });
  await checkNoTechLeaks("Route / Qualifying Live");

  await page.locator("#session-race-btn").click();
  await page.locator("#mode-live-btn").click();
  await page.waitForSelector("#live-step-btn", { timeout: 10000 });
  await page.locator("#live-play-btn").click();
  await page.locator("#live-step-btn").click();
  await page.waitForFunction(
    () => document.body.innerText.includes("Live race day monitor"),
    { timeout: 10000 },
  );
  await checkNoTechLeaks("Live Race Day Mode");

  // 2. `/qualifying` Telemetry Studio (20Hz Corner Braking + Mini-Sectors)
  await page.evaluate(() => window.scrollTo(0, 0));
  await page.locator("#nav-qualifying").click();
  await page.waitForSelector("#qualifying-call-sheet", { timeout: 10000 });
  await page.waitForFunction(
    () => document.body.innerText.includes("20Hz car telemetry and corner braking diagnostics"),
    { timeout: 10000 },
  );
  await checkNoTechLeaks("Route /qualifying Telemetry");
  await page.waitForTimeout(800);
  await page.screenshot({ path: path.join(SHOT_DIR, "apex-04-qualifying-20hz.png") });

  // 3. `/learn` First-Principles Field Guide (Editorial Essay + Sticky Interactive Lab)
  await page.locator("#nav-learn").click();
  await page.waitForSelector("#lab1-toggle-fuel", { timeout: 10000 });
  await checkNoTechLeaks("Route /learn Ch01");
  await page.waitForTimeout(500);
  await page.screenshot({ path: path.join(SHOT_DIR, "apex-05-learn-ch01.png") });

  await page.locator("#companion-topic-game-theory-crn").click();
  await page.waitForFunction(
    () => document.body.innerText.toUpperCase().includes("STACKELBERG SEQUENTIAL CALL"),
    { timeout: 10000 },
  );
  await checkNoTechLeaks("Route /learn Ch05");
  await page.waitForTimeout(400);
  await page.screenshot({ path: path.join(SHOT_DIR, "apex-06-learn-ch05.png") });

  // 4. `/benchmarks` 86-GP Scientific Scorecard
  await page.locator("#nav-benchmarks").click();
  await page.waitForFunction(
    () =>
      document.body.innerText.includes("CLIFF-GBDT") &&
      document.body.innerText.includes("SC-HAWKES") &&
      document.body.innerText.includes("NEGATIVE_REJECTED"),
    undefined,
    { timeout: 10000 },
  );
  await checkNoTechLeaks("Route /benchmarks");
  await page.waitForTimeout(500);
  await page.screenshot({ path: path.join(SHOT_DIR, "apex-07-benchmarks.png") });

  await browser.close();

  if (errors.length > 0) {
    console.error(JSON.stringify({ ok: false, errors }, null, 2));
    process.exit(1);
  }
  console.log(JSON.stringify({ ok: true, screenshots: 13, errors: [] }));
} finally {
  server.kill("SIGTERM");
}
