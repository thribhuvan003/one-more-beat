import { MicIcon, SquareIcon } from "lucide-react"
import { useEffect, useRef, useState } from "react"
import { Button } from "@/components/ui/button"
import type { Engine, Lanes } from "@/engine/client"
import { createLane } from "@/engine/policy.js"

const LIMIT_S = 30, BEHIND_MS = 200
type State = { speaking: boolean; quiet: number; sound?: number; question?: number }
const fresh: State = { speaking: false, quiet: 0 }

/** Live version of the demo. Frames go from the microphone to the engine and are then gone. */
export function Microphone({ make, lanes }: { make: () => Promise<Engine>; lanes: Lanes }) {
  const [line, setLine] = useState("What’s the full ten-digit number?")
  const [on, setOn] = useState(false)
  const [state, setState] = useState(fresh)
  const [problem, setProblem] = useState("")
  const meter = useRef<HTMLDivElement>(null), stopRef = useRef(() => {})

  const stop = () => { stopRef.current(); stopRef.current = () => {}; setOn(false) }
  useEffect(() => {
    const hide = () => document.hidden && stop()
    document.addEventListener("visibilitychange", hide)
    return () => { document.removeEventListener("visibilitychange", hide); stop() }
  }, [])

  async function start() {
    setProblem(""); setState(fresh)
    if (!navigator.mediaDevices) return setProblem("Open this page over HTTPS or try a sample.")
    let stream: MediaStream
    try {
      stream = await navigator.mediaDevices.getUserMedia({ audio: true })
    } catch {
      return setProblem("Microphone permission is off. Try a sample instead.")
    }
    const context = new AudioContext()
    stopRef.current = () => { stream.getTracks().forEach((t) => t.stop()); void context.close() }
    await context.audioWorklet.addModule(`${import.meta.env.BASE_URL}worklet.js`)
    const node = new AudioWorkletNode(context, "to16k")
    const engine = await make()
    engine.ask(line)
    const sound = createLane(lanes.sound), question = createLane(lanes.question)
    const live: State = { ...fresh }
    let first = 0
    node.port.onmessage = ({ data: { frame, index } }) => {
      const t = context.currentTime * 1000
      if (index === 0) first = t
      if (t - first - index * 20 > BEHIND_MS) { stop(); return setProblem("This device fell behind. Start again to retry.") }
      if (index * 20 >= LIMIT_S * 1000) return stop()
      const out = engine.push(frame)
      live.speaking = out[0] > 0
      live.quiet = live.speaking ? 0 : live.quiet + 20
      if (live.speaking) live.sound = live.question = undefined
      if (sound(out)) live.sound = live.quiet
      if (question(out)) live.question = live.quiet
      const level = Math.sqrt(frame.reduce((s: number, v: number) => s + v * v, 0) / frame.length)
      if (meter.current) meter.current.style.transform = `scaleX(${Math.min(1, level * 8)})`
      if (index % 3 === 0 || live.sound === live.quiet || live.question === live.quiet) setState({ ...live })
    }
    context.createMediaStreamSource(stream).connect(node)
    setOn(true)
  }

  const say = (reply?: number) => reply !== undefined ? `Would reply after ${reply} ms of quiet` : !on ? "Not listening" : state.speaking ? "Listening" : "Waiting"
  return (
    <section id="microphone" className="grid gap-5">
      <h2>Try to fool it with your own voice</h2>
      <p className="max-w-prose text-muted-foreground">Read out a made-up phone number and stop halfway. Your audio stays in this tab and is not kept.</p>
      <div className="flex flex-wrap items-end gap-3">
        <label className="grid flex-1 basis-72 gap-1">
          <span className="text-sm text-muted-foreground">The bot asks</span>
          <input value={line} disabled={on} onChange={(e) => setLine(e.target.value)}
            className="rounded-md border border-input bg-surface px-3 py-2 outline-none focus-visible:ring-[3px] focus-visible:ring-ring/50 disabled:opacity-60" />
        </label>
        <Button size="lg" onClick={on ? stop : start} variant={on ? "destructive" : "default"} className={on ? "bg-cut hover:bg-cut/90" : ""}>
          {on ? <SquareIcon /> : <MicIcon />}{on ? "Stop and clear" : "Start microphone"}
        </Button>
      </div>
      <div className="h-1.5 overflow-hidden rounded bg-secondary" aria-hidden>
        <div ref={meter} className="h-full origin-left scale-x-0 bg-foreground transition-transform duration-75" />
      </div>
      <dl className="grid gap-3 sm:grid-cols-2">
        {([["Sound only", state.sound], ["Sound and question", state.question]] as const).map(([name, reply]) => (
          <div key={name} className={`rounded-lg border px-4 py-3 transition-colors ${reply !== undefined ? "border-wait bg-wait-soft" : "bg-surface"}`}>
            <dt className="text-sm text-muted-foreground">{name}</dt>
            <dd className="text-lg font-semibold tabular-nums">{say(reply)}</dd>
          </div>
        ))}
      </dl>
      <p role="alert" className="text-cut empty:hidden">{problem}</p>
    </section>
  )
}
