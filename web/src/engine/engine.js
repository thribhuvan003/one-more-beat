// The Rust engine (engine/src/lib.rs) as one small object. No imports, so it runs in a worker, a page or Node.
export const FRAME = 320;

export async function createEngine(wasm, model, wordIds) {
  const { instance } = await WebAssembly.instantiate(wasm);
  const x = instance.exports;
  const at = x.alloc(model.byteLength);
  new Uint8Array(x.memory.buffer, at, model.byteLength).set(new Uint8Array(model));
  const e = x.load(at, model.byteLength);
  let samples, out;
  const view = () => {  // memory that grows leaves old views empty, so take them again
    samples = new Float32Array(x.memory.buffer, x.samples(e), FRAME);
    out = new Float32Array(x.memory.buffer, x.out(e), 3);
  };
  view();
  return {
    reset: () => x.reset(e),
    ask(line) {
      new Uint32Array(x.memory.buffer, x.ids(e), 32).set(wordIds(line));
      x.ask(e);
      view();
    },
    /** 320 samples at 16 kHz -> logits [speaking, finished by sound, finished by sound and question]. */
    push(frame) { samples.set(frame); x.push(e); return out; },
  };
}
