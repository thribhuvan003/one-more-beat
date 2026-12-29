import { createEngine, FRAME } from "./engine.js"
import { createLane, STEP } from "./policy.js"
import { wordIds } from "./words.js"

export type Lane = { score: number; threshold: number; wait: number }
export type Lanes = { sound: Lane; question: Lane }
export type Engine = Awaited<ReturnType<typeof createEngine>>

const url = (name: string) => `${import.meta.env.BASE_URL}model/${name}`
async function fetchBytes(name: string) {
  const res = await fetch(url(name))
  if (!res.ok) throw new Error(`${name}: ${res.status}`)
  return res.arrayBuffer()
}

/** Everything the page needs to decide on this device: about a megabyte, fetched once. */
export async function loadEngine() {
  const [wasm, model, pieces, lanes] = await Promise.all([
    fetchBytes("engine.wasm"), fetchBytes("model.bin"),
    fetch(url("words.json")).then((r) => r.json()), fetch(url("policy.json")).then((r) => r.json()),
  ])
  const split = wordIds(pieces)
  const make = () => createEngine(wasm, model, split)
  return { engine: await make(), make, lanes: lanes as Lanes, embed: embedder(split, model, pieces.length + 1) }
}

/** Average word vector of a text. The vectors are the tail of model.bin, already here for the question branch. */
function embedder(split: (text: string) => number[], model: ArrayBuffer, rows: number) {
  const size = 64, table = new Int8Array(model, model.byteLength - rows * size)
  return (text: string) => {
    const v = new Float32Array(size)
    for (const id of split(text)) for (let i = 0; i < size; i++) v[i] += table[id * size + i]
    const norm = Math.hypot(...v) || 1
    return v.map((x) => x / norm)
  }
}

/** Run a whole recording and return the times, in ms, at which each lane would reply. */
export function decide(engine: Engine, lanes: Lanes, line: string, pcm: Float32Array) {
  engine.reset()
  engine.ask(line)
  const sound = createLane(lanes.sound), question = createLane(lanes.question)
  const replies = { sound: [] as number[], question: [] as number[] }
  const t0 = performance.now()
  let ms = 0
  for (let i = 0; i + FRAME <= pcm.length; i += FRAME) {
    const out = engine.push(pcm.subarray(i, i + FRAME))
    ms += STEP
    if (sound(out)) replies.sound.push(ms)
    if (question(out)) replies.question.push(ms)
  }
  return { ...replies, took: performance.now() - t0 }
}

export async function loadWav(src: string) {
  const buf = await (await fetch(src)).arrayBuffer()
  return Float32Array.from(new Int16Array(buf, 44), (v) => v / 32768)
}
