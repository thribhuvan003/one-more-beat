// The resampler keeps time: 8 s in gives 8 s out at every device rate and block size, and a click stays put.
import assert from "node:assert";
import { readFileSync } from "node:fs";
import test from "node:test";
import vm from "node:vm";

const source = readFileSync(new URL("../web/public/worklet.js", import.meta.url), "utf8");

function record(rate, block, click) {
  let Processor;
  const frames = [];
  class AudioWorkletProcessor { port = { postMessage: (m) => frames.push(m) }; }
  vm.runInNewContext(source, { AudioWorkletProcessor, sampleRate: rate, Float32Array, Math, registerProcessor: (_, p) => (Processor = p) });
  const p = new Processor();
  for (let i = 0; i < rate * 8; i += block) {
    const x = new Float32Array(Math.min(block, rate * 8 - i));
    if (click >= i && click < i + x.length) x[click - i] = 1;
    p.process([[x, x]]);
  }
  return { samples: frames.length * 320 + p.n, frames };
}

for (const rate of [16000, 44100, 48000, 96000])
  for (const block of [128, 100]) {
    test(`${rate} Hz in blocks of ${block}`, () => {
      const click = Math.round(rate * 7.5), { samples, frames } = record(rate, block, click);
      assert.ok(Math.abs(samples - 128000) <= 1, `${samples} samples`);
      const x = frames.flatMap((f) => [...f.frame]);
      const heard = x.indexOf(Math.max(...x.slice(119000, 121000)), 119000);
      assert.ok(Math.abs(heard - 120000 - (31 * 16000) / rate) <= 1.5, `click at ${heard}`);
      assert.deepEqual(frames.map((f) => f.index), frames.map((_, i) => i));
    });
  }
