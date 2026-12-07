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

  // 1. `/` Full-Viewport Pit Wall Hero + Inline Race Decision Console (Replay Audit)
  await page.goto(BASE_URL, { waitUntil: "networkidle" });
  await page.waitForSelector('[data-stage-ready="true"]', { timeout: 15000 });
  await page.waitForSelector("#decision-console", { timeout: 10000 });
  await page.waitForSelector("#radio-call-panel", { timeout: 10000 });
  await page.waitForFunction(
    () =>
      document.body.innerText.includes("SOLVED IN") &&
      document.body.innerText.toUpperCase().includes("STACKELBERG"),
    { timeout: 15000 },
  );
  await checkNoTechLeaks("Route / Pit Wall");
  await page.waitForTimeout(800);
  await page.screenshot({ path: path.join(SHOT_DIR, "apex-01-pitwall-hero.png") });

  // Scroll to inline Race Decision Console and fire one-click Safety Car & Rival Cover triggers
  await page.locator("#decision-console").scrollIntoViewIfNeeded();
  await page.locator("#trigger-sc_now").click();
  await page.waitForFunction(
    () => document.querySelector("#radio-call-panel")?.textContent?.includes("ms") ?? false,
    { timeout: 10000 },
  );
  await page.waitForTimeout(400);
  await page.locator("#trigger-rival_boxes_now").click();
  await page.waitForFunction(
    () => document.querySelector("#radio-call-panel")?.textContent?.includes("Nash") ?? false,
    { timeout: 10000 },
  );
  await checkNoTechLeaks("Decision Console Triggers");
  await page.waitForTimeout(350);
  await page.screenshot({ path: path.join(SHOT_DIR, "apex-02-decision-console.png") });

  // Switch to Live Race Day mode, advance +1 lap, verify anti-hindsight lock & Live Monitor
  await page.evaluate(() => window.scrollTo(0, 0));
  await page.locator("#mode-live-btn").click();
  await page.waitForSelector("#live-step-btn", { timeout: 10000 });
  await page.locator("#live-play-btn").click(); // pause auto-ticker for deterministic capture
  await page.locator("#live-step-btn").click();
  await page.locator("#decision-console").scrollIntoViewIfNeeded();
  await page.waitForFunction(
    () => document.body.innerText.includes("Live race day monitor"),
    { timeout: 10000 },
  );
  await checkNoTechLeaks("Live Race Day Mode");
  await page.waitForTimeout(350);
  await page.screenshot({ path: path.join(SHOT_DIR, "apex-03-live-raceday.png") });

  // 2. `/qualifying` Qualifying Studio + Qualifying Call Sheet
  await page.evaluate(() => window.scrollTo(0, 0));
  await page.locator("#nav-qualifying").click();
  await page.waitForSelector("#qualifying-call-sheet", { timeout: 10000 });
  await page.waitForFunction(
    () => document.body.innerText.includes("20Hz car telemetry and corner braking diagnostics"),
    { timeout: 10000 },
  );
  await checkNoTechLeaks("Route /qualifying");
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
      document.body.innerText.includes("NEGATIVE_REJECTED"),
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
  console.log(JSON.stringify({ ok: true, screenshots: 7, errors: [] }));
} finally {
  server.kill("SIGTERM");
}
