// Uses the built page the way a visitor would. Usage: node tests/page.mjs   (after `npm run build` in web/)
import assert from "node:assert";
import { readFileSync } from "node:fs";
import { createRequire } from "node:module";
import { serve } from "./serve.mjs";
const { chromium } = createRequire(new URL("../bench/", import.meta.url))("playwright-core");

const root = new URL("..", import.meta.url).pathname, site = await serve(new URL("../web/dist/", import.meta.url)), home = site.url;
const clips = JSON.parse(readFileSync(`${root}web/public/samples/clips.json`));
const browser = await chromium.launch({
  executablePath: process.env.CHROME ?? "/usr/bin/google-chrome",
  args: ["--no-sandbox", "--autoplay-policy=no-user-gesture-required", "--use-fake-ui-for-media-stream", "--use-fake-device-for-media-stream",
    `--use-file-for-fake-audio-capture=${root}web/public/samples/${clips[0].id}.wav%noloop`],
});

async function open(options = {}) {
  const context = await browser.newContext({ viewport: { width: 1280, height: 900 }, permissions: ["microphone"], ...options });
  const page = await context.newPage();
  const seen = { errors: [], away: [] };
  page.on("pageerror", (e) => seen.errors.push(e.message));
  page.on("console", (m) => m.type() === "error" && seen.errors.push(m.text()));
  page.on("request", (r) => (r.method() !== "GET" || ![home, "data:", "blob:"].some((ours) => r.url().startsWith(ours))) && seen.away.push(r.url()));
  await page.goto(home);
  await page.getByRole("button", { name: "Play answer" }).and(page.locator(":enabled")).waitFor();
  return { page, seen };
}

const checks = {
  async "every sample plays to a result"() {
    const { page, seen } = await open();
    for (const clip of clips) {
      await page.getByRole("button", { name: clip.label }).click();
      await page.getByRole("button", { name: "Play answer" }).click();
      await page.evaluate(() => { document.querySelector("audio").playbackRate = 8; });
      await page.getByRole("button", { name: "Replay" }).waitFor({ timeout: 20000 });
      const said = page.locator("[aria-label=Demo]").getByRole("status").getByText(/^(Both make the same call|Sound only)/);
      console.log("   ", clip.id, "|", await said.innerText({ timeout: 2000 }));
    }
    assert.deepEqual(seen, { errors: [], away: [] });
  },
  async "the microphone reaches both lanes and nothing is sent"() {
    const { page, seen } = await open();
    await page.getByRole("button", { name: "Start microphone" }).click();
    await page.locator("#microphone dd", { hasText: "Would reply after" }).first().waitFor({ timeout: 15000 });
    await page.getByRole("button", { name: "Stop and clear" }).click();
    assert.equal(await page.locator("[role=alert]").textContent(), "");
    assert.deepEqual(seen, { errors: [], away: [] });
  },
  async "a blocked microphone says what to do"() {
    const { page } = await open();
    await page.evaluate(() => { navigator.mediaDevices.getUserMedia = () => Promise.reject(new Error("no")); });
    await page.getByRole("button", { name: "Start microphone" }).click();
    await page.getByText("Microphone permission is off").waitFor();
  },
  async "keyboard, narrow screen and reduced motion"() {
    const { page } = await open({ viewport: { width: 360, height: 780 }, reducedMotion: "reduce" });
    assert(await page.evaluate(() => document.documentElement.scrollWidth <= innerWidth), "page scrolls sideways at 360 px");
    await page.getByRole("button", { name: "Play answer" }).focus();
    await page.keyboard.press("Enter");
    await page.getByRole("button", { name: "Pause", exact: true }).waitFor();
    await page.getByLabel("Your question").fill("where does it fail");
    await page.keyboard.press("Enter");
    assert.equal(await page.getByRole("log").locator("> div").count(), 1);
  },
  async "patience slider and speed button"() {
    const { page } = await open();
    const before = await page.locator("[aria-label=Demo] dl").innerText();
    await page.getByRole("slider").press("End");
    await page.waitForFunction((old) => document.querySelector("[aria-label=Demo] dl").innerText !== old, before);
    await page.getByRole("button", { name: "Measure on this device" }).click();
    await page.getByText(/times faster than real time/).waitFor();
  },
  async "a model that does not load can be retried"() {
    const context = await browser.newContext(), page = await context.newPage();
    await page.route("**/model.bin", (r) => r.abort());
    await page.goto(home);
    await page.getByText("The model couldn’t load.").waitFor();
    await page.unroute("**/model.bin");
    await page.getByRole("button", { name: "Retry" }).click();
    await page.getByRole("button", { name: "Play answer" }).waitFor();
  },
};

let failed = 0;
await Promise.all(Object.entries(checks).map(([name, run]) => run().then(() => console.log("ok  ", name), (e) => { failed++; console.log("FAIL", name, e.message); })));
await browser.close();
site.close();
process.exit(failed);
