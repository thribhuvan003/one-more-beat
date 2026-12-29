// Times one 20 ms step in this browser: our Rust engine, then ONNX Runtime Web on the same network and audio.
import * as ort from "./node_modules/onnxruntime-web/dist/ort.wasm.bundle.min.mjs";
import { createEngine, FRAME } from "../web/src/engine/engine.js";
import { wordIds } from "../web/src/engine/words.js";

const bytes = async (url) => { const r = await fetch(url); if (!r.ok) throw new Error(url); return r.arrayBuffer(); };
const pcm = Float32Array.from(new Int16Array(await bytes("../web/public/samples/phone.wav"), 44), (v) => v / 32768);
const steps = Math.floor(pcm.length / FRAME), ROUNDS = 5;
ort.env.wasm.numThreads = 1;
const option = { executionProviders: ["wasm"] };

/** Whole-clip runs, so the browser's coarse clock doesn't matter. One warm-up round is dropped. */
async function time(round, count) {
  const ms = [];
  for (let i = 0; i <= ROUNDS; i++) { const t = performance.now(); await round(); ms.push((performance.now() - t) / count); }
  return ms.slice(1);
}

async function rust() {
  const model = "../web/public/model/";
  const split = wordIds(await (await fetch(model + "words.json")).json());
  const engine = await createEngine(await bytes(model + "engine.wasm"), await bytes(model + "model.bin"), split);
  engine.ask("what is your phone number");
  let last;
  const ms = await time(() => { engine.reset(); for (let i = 0; i < steps; i++) last = engine.push(pcm.subarray(i * FRAME, (i + 1) * FRAME)); }, steps);
  return { ms, last: [...last].slice(0, 2) };
}

async function onnx() {
  const net = await ort.InferenceSession.create("audio.onnx", option);
  const names = net.inputNames.slice(1);
  let last;
  const ms = await time(async () => {
    let state = Object.fromEntries(net.inputMetadata.slice(1).map((m) => [m.name, new ort.Tensor("float32", new Float32Array(m.shape.reduce((a, b) => a * b)), m.shape)]));
    for (let i = 0; i < steps; i++) {
      const out = await net.run({ chunk: new ort.Tensor("float32", pcm.subarray(i * FRAME, (i + 1) * FRAME), [1, FRAME]), ...state });
      state = Object.fromEntries(names.map((n) => [n, out[n + "_next"]]));
      last = out.out.data;
    }
  }, steps);
  return { ms, last: [...last] };
}

/** One Smart Turn v3.2 decision on its fixed 8 s window. Its own log-mel step is not included. */
async function smartTurn() {
  const net = await ort.InferenceSession.create("smart-turn.onnx", option);
  const x = new ort.Tensor("float32", new Float32Array(80 * 800), [1, 80, 800]);
  return { ms: await time(() => net.run({ input_features: x }), 1) };
}

window.result = { rust: await rust(), onnx: await onnx(), smartTurn: await smartTurn() };
