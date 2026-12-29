import { createEngine, FRAME } from "./engine.js"
import { createLane, STEP } from "./policy.js"
import { wordIds } from "./words.js"

/** cut and mean were measured on practice calls: pauses cut into, in %, and the wait after a finished answer, in ms. */
export type Lane = { score: number; threshold: number; wait: number; cut: number; mean: number }
export type Lanes = { most: number; sound: Lane; question: Lane }
export type Engine = Awaited<ReturnType<typeof createEngine>>

const url = (name: string) => `${import.meta.env.BASE_URL}model/${name}`
async function fetchBytes(name: string) {
  const res = await fetch(url(name))
  if (!res.ok) throw new Error(`${name}: ${res.status}`)
  return res.arrayBuffer()
}

/** Everything the page needs to decide on this device: about a megabyte, fetched once. */
export async function loadEngine() {
  const [wasm, model, pieces, settings] = await Promise.all([
    fetchBytes("engine.wasm"), fetchBytes("model.bin"),
    fetch(url("words.json")).then((r) => r.json()), fetch(url("policy.json")).then((r) => r.json()),
  ])
  const split = wordIds(pieces)
  const make = () => createEngine(wasm, model, split)
  return { engine: await make(), make, settings: settings as Lanes[], embed: embedder(split, model, pieces.length + 1) }
}

/** Average word vector of a text. The vectors are the tail of model.bin, already here for the question branch. */
export function embedder(split: (text: string) => number[], model: ArrayBuffer, rows: number) {
  const size = 64, table = new Int8Array(model, model.byteLength - rows * size)
  return (text: string) => {
    const v = new Float32Array(size)
    for (const id of split(text)) for (let i = 0; i < size; i++) v[i] += table[id * size + i]
    const norm = Math.hypot(...v) || 1
    return v.map((x) => x / norm)
  }
}

/** Every score for a recording, one entry per 20 ms, and how long that took. */
export function listen(engine: Engine, line: string, pcm: Float32Array) {
  engine.reset()
  engine.ask(line)
  const scores: Float32Array[] = [], t0 = performance.now()
  for (let i = 0; i + FRAME <= pcm.length; i += FRAME) scores.push(engine.push(pcm.subarray(i, i + FRAME)).slice())
  return { scores, took: performance.now() - t0 }
}

/** When a lane would first reply, in ms. */
export function firstReply(scores: Float32Array[], lane: Lane) {
  const at = scores.findIndex(createLane(lane))
  return at < 0 ? undefined : (at + 1) * STEP
}

export async function loadWav(src: string) {
  const buf = await (await fetch(src)).arrayBuffer()
  return Float32Array.from(new Int16Array(buf, 44), (v) => v / 32768)
}
