import { facts } from "./facts.ts"

const SURE = 0.54

/** The answer whose prepared questions come closest, or undefined when none is close enough. */
export function matcher(embed: (text: string) => Float32Array) {
  const known = facts.flatMap((f) => f.asked.map((q) => ({ v: embed(q), answer: f.answer })))
  return (question: string) => {
    const v = embed(question), near = (k: Float32Array) => k.reduce((sum, x, i) => sum + x * v[i], 0)
    const best = known.map((k) => ({ s: near(k.v), answer: k.answer })).reduce((a, b) => (b.s > a.s ? b : a))
    return best.s >= SURE ? best.answer : undefined
  }
}
