import { motion } from "motion/react"
import { useState } from "react"
import { Button } from "@/components/ui/button"
import { listen, type Engine } from "@/engine/client"
import r from "@/results.json"

const VIEWS = [
  { key: "wait_ms_at_5pct", label: "Wait after the caller finishes", unit: " ms", note: "Every model set to cut in on at most 5% of pauses." },
  { key: "cut_pct_at_600ms", label: "Pauses cut into", unit: "%", note: "Every model set to reply within 600 ms on average." },
] as const

/** Shorter is better in both views. Rows keep their colour and slide to their new rank. */
function Benchmark() {
  const [view, setView] = useState<(typeof VIEWS)[number]>(VIEWS[0])
  const rows = [...r.benchmark].sort((a, b) => a[view.key] - b[view.key])
  const top = rows[rows.length - 1][view.key]
  return (
    <div className="grid gap-4 rounded-xl border bg-surface p-5 sm:p-8">
      <div role="group" aria-label="Measure" className="flex flex-wrap gap-2">
        {VIEWS.map((v) => <Button key={v.key} size="sm" variant={v === view ? "default" : "secondary"} aria-pressed={v === view} onClick={() => setView(v)}>{v.label}</Button>)}
      </div>
      <ol className="grid gap-3">
        {rows.map((m) => (
          <motion.li key={m.name} layout="position" layoutDependency={view} transition={{ type: "spring", stiffness: 380, damping: 36 }}
            className={`grid items-center gap-x-4 sm:grid-cols-[15rem_1fr] ${m.ours ? "font-semibold" : ""}`}>
            <span>{m.name}</span>
            <span className="flex items-center gap-3">
              <motion.span className={`h-4 rounded-r-[4px] ${m.ours ? "bg-wait" : "bg-input"}`} initial={false} animate={{ width: `${(m[view.key] / top) * 80}%` }} />
              <span className="whitespace-nowrap tabular-nums">{m[view.key]}{view.unit}</span>
            </span>
          </motion.li>
        ))}
      </ol>
      <p className="text-sm text-muted-foreground">{view.note} Shorter is better. LiveKit eot-bench, English, {r.benchmark_turns.toLocaleString("en")} turns. Our model saw it once, after everything was frozen.</p>
    </div>
  )
}

/** Runs the shipped engine on half a minute of made-up sound, right here. */
function Speed({ make }: { make?: () => Promise<Engine> }) {
  const [mine, setMine] = useState<number>()
  async function measure() {
    const engine = await make!(), sound = Float32Array.from({ length: 16000 * 30 }, () => Math.random() * 0.1 - 0.05)
    listen(engine, "", sound.subarray(0, 16000)) // warm up
    setMine(listen(engine, "", sound).took / 1500)
  }
  return (
    <div className="flex flex-wrap items-center gap-x-5 gap-y-3 rounded-xl border bg-surface p-5">
      <Button size="lg" variant="secondary" disabled={!make} onClick={measure}>Measure on this device</Button>
      <p role="status">{mine === undefined ? `Ours took ${r.speed_ms} ms per 20 ms of sound. Check yours.` : <><strong>{mine.toFixed(2)} ms per 20 ms of sound here</strong>, {Math.round(20 / mine)} times faster than real time.</>}</p>
    </div>
  )
}

export function Results({ make }: { make?: () => Promise<Engine> }) {
  return (
    <section id="results" className="grid gap-6">
      <h2>Results</h2>
      <Benchmark />
      <dl className="grid gap-x-10 gap-y-6 sm:grid-cols-3">
        {r.numbers.map((n) => (
          <div key={n.what}>
            <dt className="text-muted-foreground">{n.what}</dt>
            <dd><strong className="block text-2xl">{n.value}</strong>{n.against}</dd>
          </div>
        ))}
      </dl>
      <Speed make={make} />
      <div className="grid max-w-prose gap-2">
        <h3 className="text-lg font-semibold">Does knowing the question help?</h3>
        {r.question.map((line) => <p key={line}>{line}</p>)}
      </div>
    </section>
  )
}
