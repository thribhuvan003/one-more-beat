// Runs the shipped WASM and word splitter on DIR/x.f32, writes DIR/out.f32, prints the time per 20 ms frame.
import assert from "node:assert";
import { readFileSync, writeFileSync } from "node:fs";
import { createEngine, FRAME } from "../web/src/engine/engine.js";
import { wordIds } from "../web/src/engine/words.js";

const dir = process.argv[2], model = new URL("../web/public/model/", import.meta.url);
const split = wordIds(JSON.parse(readFileSync(new URL("words.json", model))));
const { line, ids } = JSON.parse(readFileSync(`${dir}/line.json`));
assert.deepEqual(split(line), ids);
const engine = await createEngine(readFileSync(new URL("engine.wasm", model)), readFileSync(`${dir}/model.bin`), split);
engine.ask(line);
const x = new Float32Array(new Uint8Array(readFileSync(`${dir}/x.f32`)).buffer);
const out = [], ms = [];
for (let i = 0; i + FRAME <= x.length; i += FRAME) {
  const t = performance.now();
  const y = engine.push(x.subarray(i, i + FRAME));
  ms.push(performance.now() - t);
  out.push(...y);
}
writeFileSync(`${dir}/out.f32`, new Uint8Array(new Float32Array(out).buffer));
ms.sort((a, b) => a - b);
console.log(`median ${ms[ms.length >> 1].toFixed(3)} ms per frame, p95 ${ms[Math.floor(ms.length * 0.95)].toFixed(3)} ms`);
