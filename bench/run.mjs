// Usage: node run.mjs [chrome path]. Needs audio.onnx (training/export.py) and smart-turn.onnx (v3.2 cpu) in this folder.
import { readFileSync, writeFileSync } from "node:fs";
import { gzipSync } from "node:zlib";
import { cpus } from "node:os";
import { chromium } from "playwright-core";
import { serve } from "../tests/serve.mjs";

const root = new URL("..", import.meta.url), site = await serve(root);
const browser = await chromium.launch({ executablePath: process.argv[2] ?? "/usr/bin/google-chrome", args: ["--no-sandbox"] });
const page = await browser.newPage();
page.on("pageerror", (e) => { console.error(e); process.exit(1); });
await page.goto(site.url + "bench/");
await page.waitForFunction("window.result", null, { timeout: 100000 });
const { rust, onnx, smartTurn } = await page.evaluate("window.result");
const chrome = browser.version();
await browser.close(); site.close();

const drift = Math.max(...rust.last.map((v, i) => Math.abs(v - onnx.last[i])));
const size = (...files) => { const all = files.map((f) => readFileSync(new URL(f, root))); return { bytes: all.reduce((n, b) => n + b.length, 0), gzip: all.reduce((n, b) => n + gzipSync(b).length, 0) }; };
const median = (ms) => ms.sort((a, b) => a - b)[ms.length >> 1];
const ort = "bench/node_modules/onnxruntime-web/dist/", model = "web/public/model/";
const report = {
  machine: cpus()[0].model, chrome, threads: 1,
  rust: { ms_per_20ms: median(rust.ms), runs: rust.ms, download: size(model + "engine.wasm", model + "model.bin", model + "words.json", "web/src/engine/engine.js", "web/src/engine/words.js") },
  onnx_runtime_web: { ms_per_20ms: median(onnx.ms), runs: onnx.ms, download: size(ort + "ort.wasm.bundle.min.mjs", ort + "ort-wasm-simd-threaded.wasm", "bench/audio.onnx") },
  smart_turn_v3_2_int8: { ms_per_decision: median(smartTurn.ms), runs: smartTurn.ms, download: size(ort + "ort.wasm.bundle.min.mjs", ort + "ort-wasm-simd-threaded.wasm", "bench/smart-turn.onnx") },
  largest_score_difference: drift,
};
writeFileSync(new URL("evaluation/speed.json", root), JSON.stringify(report, null, 1));
console.log(JSON.stringify(report, null, 1));
