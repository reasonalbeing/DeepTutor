/**
 * P-018 repeatable browser benchmark: composer height measurement in a long
 * conversation DOM. REAL Chromium measurement, not a synthetic constant.
 *
 * Reproduces the exact mirror measurement from
 * web/lib/use-auto-sized-textarea.ts inside a page with 500 / 1000
 * message-like cards. Each simulated key dirties one chat row (a React commit
 * / streamed delta) before measuring, so reading mirror.scrollHeight is a
 * forced synchronous layout.
 *
 * Strategies (60 keys each, six bursts of ten):
 *   sync-per-key : measure on every key, in the same task (pre-P-018
 *                  useLayoutEffect([value]) behaviour).
 *   raf-batched  : cancel the previously queued frame and queue a new one on
 *                  every key, so a burst shares one measurement (P-018).
 *
 * Layout work is read per strategy from Chrome DevTools Protocol Performance
 * metrics (LayoutCount / LayoutDuration / RecalcStyleDuration).
 *
 * Run from web/:  node tests/perf/p018-autosize-bench.mjs
 * Optional env: P018_CHROMIUM_PATH=<path to chrome-headless-shell.exe>
 * Results: tests/perf/p018-bench-results.json
 *
 * [local patch: P-018]
 */

import { chromium } from "playwright";
import { existsSync, writeFileSync } from "node:fs";
import { fileURLToPath } from "node:url";
import { dirname, join } from "node:path";

const here = dirname(fileURLToPath(import.meta.url));
const outPath = join(here, "p018-bench-results.json");
const SIZES = [500, 1000];
const BURSTS = 6;
const KEYS_PER_BURST = 10;

const cachedShell = join(
  process.env.LOCALAPPDATA || "",
  "ms-playwright",
  "chromium_headless_shell-1208",
  "chrome-headless-shell-win64",
  "chrome-headless-shell.exe",
);
const launchOptions = { headless: true };
if (process.env.P018_CHROMIUM_PATH) launchOptions.executablePath = process.env.P018_CHROMIUM_PATH;
else if (existsSync(cachedShell)) launchOptions.executablePath = cachedShell;
const browser = await chromium.launch(launchOptions);

const results = {
  generatedAt: new Date().toISOString(),
  strategy: "real Chromium, verbatim mirror measurement, per-strategy CDP layout metrics",
  bursts: BURSTS,
  keysPerBurst: KEYS_PER_BURST,
  order: "warmup (sync, raf) -> measured sync -> measured raf, one pass each",
  caveats: [
    "Single pass per strategy: numbers are directional, not a user-experience percentile.",
    "Synthetic markdown-like DOM in headless Chromium, not the running DeepTutor app.",
    "CDP LayoutCount includes each burst's paint; compare ratios, not absolute counts.",
    "Strategy order is fixed (sync first); cold-cache bias is reduced by a warmup pass.",
  ],
  runs: [],
};

const metricMap = (metrics) => Object.fromEntries(metrics.map((m) => [m.name, m.value]));
async function readMetrics(cdp) {
  return metricMap((await cdp.send("Performance.getMetrics")).metrics);
}
function diffMetrics(before, after) {
  return {
    layoutCount: after.LayoutCount - before.LayoutCount,
    layoutDurationMs: +((after.LayoutDuration - before.LayoutDuration) * 1000).toFixed(2),
    recalcStyleCount: after.RecalcStyleCount - before.RecalcStyleCount,
    recalcStyleDurationMs: +((after.RecalcStyleDuration - before.RecalcStyleDuration) * 1000).toFixed(2),
    scriptDurationMs: +((after.ScriptDuration - before.ScriptDuration) * 1000).toFixed(2),
    taskDurationMs: +((after.TaskDuration - before.TaskDuration) * 1000).toFixed(2),
  };
}

for (const size of SIZES) {
  const page = await browser.newPage();
  const cdp = await page.context().newCDPSession(page);
  await cdp.send("Performance.enable");
  await page.setContent("<!doctype html><html><body><div id='msgs'></div><textarea id='composer'></textarea></body></html>");
  await page.evaluate((n) => {
    const msgs = document.getElementById("msgs");
    const frag = document.createDocumentFragment();
    for (let i = 0; i < n; i += 1) {
      const card = document.createElement("div");
      card.className = "msg";
      card.style.cssText = "padding:12px 0;border-bottom:1px solid #ddd;max-width:900px";
      card.innerHTML =
        `<h3 style="font-size:15px;margin:0 0 6px">Message ${i}</h3>` +
        `<p style="margin:0 0 6px;line-height:1.6">` +
        "The regression analysis of covariance and monthly mean fields ".repeat(3) +
        `</p><pre style="white-space:pre-wrap;font-size:12px"><code>for i in range(${i}): x += i</code></pre>`;
      frag.appendChild(card);
    }
    msgs.appendChild(frag);
    const el = document.getElementById("composer");
    el.style.cssText =
      "box-sizing:border-box;width:680px;font:16px/1.6 sans-serif;padding:8px 12px;border:1px solid #888;height:auto";

    const MEASUREMENT_STYLES = [
      "box-sizing", "width", "font-family", "font-size", "font-weight",
      "font-style", "font-stretch", "font-variant", "font-feature-settings",
      "font-variation-settings", "line-height", "letter-spacing", "word-spacing",
      "text-indent", "text-transform", "text-align", "direction", "tab-size",
      "white-space", "word-break", "overflow-wrap",
      "padding-top", "padding-right", "padding-bottom", "padding-left",
      "border-top-width", "border-right-width", "border-bottom-width",
      "border-left-width", "border-style",
    ];
    const doc = el.ownerDocument;
    function measure() {
      const computed = doc.defaultView.getComputedStyle(el);
      const mirror = doc.createElement("textarea");
      mirror.rows = el.rows;
      mirror.wrap = el.wrap;
      mirror.value = el.value;
      mirror.tabIndex = -1;
      mirror.setAttribute("aria-hidden", "true");
      for (const p of MEASUREMENT_STYLES) mirror.style.setProperty(p, computed.getPropertyValue(p));
      Object.assign(mirror.style, {
        position: "fixed", left: "-10000px", top: "0", visibility: "hidden",
        height: "auto", minHeight: "0", maxHeight: "none",
        minWidth: "0", maxWidth: "none", overflow: "hidden",
        transition: "none", pointerEvents: "none",
      });
      doc.body.appendChild(mirror);
      try {
        return mirror.scrollHeight; // forced synchronous layout
      } finally {
        mirror.remove();
      }
    }
    const cards = document.querySelectorAll(".msg");
    let key = 0;
    function typeNext() {
      key += 1;
      cards[key % cards.length].firstElementChild.textContent = `Message ${key}`;
      el.value = "a".repeat(20 + (key % 40));
    }
    const sleep = (ms) => new Promise((r) => setTimeout(r, ms));
    window.__p018 = {
      reset() { key = 0; },
      async syncStrategy(bursts, keysPerBurst) {
        const samples = [];
        const start = performance.now();
        for (let b = 0; b < bursts; b += 1) {
          for (let k = 0; k < keysPerBurst; k += 1) {
            typeNext();
            const t0 = performance.now();
            measure();
            samples.push(performance.now() - t0);
          }
          await sleep(20);
        }
        return { wallMs: performance.now() - start, measurements: samples.length, keys: key };
      },
      async rafStrategy(bursts, keysPerBurst) {
        const samples = [];
        const start = performance.now();
        for (let b = 0; b < bursts; b += 1) {
          let pending = null;
          for (let k = 0; k < keysPerBurst; k += 1) {
            typeNext();
            if (pending !== null) cancelAnimationFrame(pending);
            pending = requestAnimationFrame(() => {
              pending = null;
              const t0 = performance.now();
              measure();
              samples.push(performance.now() - t0);
            });
          }
          await new Promise((resolve) => {
            const check = () => (samples.length >= (b + 1) ? resolve() : setTimeout(check, 2));
            check();
          });
        }
        return { wallMs: performance.now() - start, measurements: samples.length, keys: key };
      },
    };
  }, size);

  // Warmup (same order as the measured passes) reduces cold-cache bias.
  await page.evaluate((k) => window.__p018.syncStrategy(1, k), KEYS_PER_BURST);
  await page.evaluate((k) => window.__p018.rafStrategy(1, k), KEYS_PER_BURST);
  await page.evaluate(() => window.__p018.reset());

  // --- sync-per-key ---
  await page.evaluate(() => window.__p018.reset());
  const syncBefore = await readMetrics(cdp);
  const sync = await page.evaluate(({ b, k }) => window.__p018.syncStrategy(b, k), { b: BURSTS, k: KEYS_PER_BURST });
  const syncAfter = await readMetrics(cdp);

  // --- raf-batched ---
  await page.evaluate(() => window.__p018.reset());
  const rafBefore = await readMetrics(cdp);
  const raf = await page.evaluate(({ b, k }) => window.__p018.rafStrategy(b, k), { b: BURSTS, k: KEYS_PER_BURST });
  const rafAfter = await readMetrics(cdp);

  const run = {
    size,
    keysPerStrategy: sync.keys,
    sync: { ...sync, cdp: diffMetrics(syncBefore, syncAfter) },
    rafBatched: { ...raf, cdp: diffMetrics(rafBefore, rafAfter) },
  };
  results.runs.push(run);
  console.log(JSON.stringify(run));
  await cdp.detach();
  await page.close();
}

await browser.close();
writeFileSync(outPath, JSON.stringify(results, null, 2) + "\n", "utf8");
console.log(`written: ${outPath}`);
