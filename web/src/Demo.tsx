import { AnimatePresence, motion, useReducedMotion } from "motion/react"
import { PauseIcon, PlayIcon, RotateCcwIcon, Volume2Icon, VolumeXIcon } from "lucide-react"
import { useEffect, useMemo, useRef, useState } from "react"
import { Button } from "@/components/ui/button"
import { firstReply, listen, loadWav, type Engine, type Lanes } from "@/engine/client"
import { LaneRow, Wave, Words, type Word } from "@/Timeline"

export type Clip = { id: string; label: string; asked: string; words: Word[]; end: number; note: string }

const seconds = (ms: number) => `${(ms / 1000).toFixed(2)} s`

/** What happened, in words. Times count from the last word before the reply, or from the end of the answer. */
function tell(reply: number | undefined, clip: Clip) {
  if (reply === undefined) return "had not replied when the recording ended"
  if (reply < clip.end) {
    const said = clip.words.filter(([, start]) => start < reply).at(-1)
    return said ? `cuts in after “${said[0]}”` : "cuts in before the first word"
  }
  return `replies ${seconds(reply - clip.end)} after the answer ends`
}

let speaker: AudioContext | undefined
function note(pitch: number, side: number) {
  speaker ??= new AudioContext()
  const tone = new OscillatorNode(speaker, { type: "triangle", frequency: pitch }), volume = new GainNode(speaker), t = speaker.currentTime
  volume.gain.setValueAtTime(0.25, t)
  volume.gain.exponentialRampToValueAtTime(0.001, t + 0.5)
  tone.connect(volume).connect(new StereoPannerNode(speaker, { pan: side })).connect(speaker.destination)
  tone.start()
  tone.stop(t + 0.5)
}

export function Demo({ engine, clips, settings, patience, onPatience }: {
  engine: Engine; clips: Clip[]; settings: Lanes[]; patience: number; onPatience: (step: number) => void
}) {
  const [clip, setClip] = useState(clips[0])
  const [asked, setAsked] = useState(clip.asked)
  const [loaded, setLoaded] = useState<{ id: string; pcm: Float32Array }>()
  const [playing, setPlaying] = useState(false)
  const [now, setNow] = useState(0) // last event passed, so React only draws when one happens; the playhead itself is a CSS variable
  const [aloud, setAloud] = useState(true)
  const audio = useRef<HTMLAudioElement>(null), stage = useRef<HTMLDivElement>(null)
  const calm = useReducedMotion()
  const src = `${import.meta.env.BASE_URL}samples/${clip.id}.wav`
  const pcm = loaded?.id === clip.id ? loaded.pcm : undefined
  const heard = useMemo(() => pcm && listen(engine, asked, pcm), [engine, asked, pcm])
  const lanes = settings[patience]
  const sound = heard && firstReply(heard.scores, lanes.sound), question = heard && firstReply(heard.scores, lanes.question)
  const length = pcm ? pcm.length / 16 : 1

  useEffect(() => {
    let live = true
    loadWav(src).then((pcm) => live && setLoaded({ id: clip.id, pcm }))
    return () => { live = false }
  }, [src, clip.id])

  useEffect(() => {
    if (!playing) return
    let frame = 0
    const tick = () => {
      const ms = audio.current!.currentTime * 1000
      const shown = calm ? Math.floor(ms / 250) * 250 : ms
      stage.current!.style.setProperty("--p", String(Math.min(shown / length, 1)))
      setNow(Math.max(0, ...[1, sound, question].filter((t) => t !== undefined && t <= ms) as number[]))
      frame = requestAnimationFrame(tick)
    }
    tick()
    return () => cancelAnimationFrame(frame)
  }, [playing, length, calm, sound, question])

  // Hearing the bot start is how an interruption feels: low note left for sound only, higher note right with the question.
  const soundIn = sound !== undefined && now >= sound, questionIn = question !== undefined && now >= question
  useEffect(() => { if (playing && aloud && soundIn) note(330, -0.6) }, [soundIn])
  useEffect(() => { if (playing && aloud && questionIn) note(494, 0.6) }, [questionIn])

  function rewind() {
    audio.current!.pause()
    audio.current!.currentTime = 0
    stage.current!.style.setProperty("--p", "0")
    setNow(0)
  }
  function choose(next: Clip) { rewind(); setClip(next); setAsked(next.asked) }
  function ask(line: string) { rewind(); setAsked(line) }
  function finish() { stage.current!.style.setProperty("--p", "1"); setNow(length); setPlaying(false) }

  const done = pcm !== undefined && now >= length
  const lines = [...new Set([clip.asked, ...clips.map((c) => c.asked)])]

  return (
    <section aria-label="Demo" className="grid gap-6 rounded-xl border bg-surface p-5 sm:p-8">
      <div role="group" aria-label="Recording" className="flex flex-wrap gap-2">
        {clips.map((c) => (
          <Button key={c.id} size="sm" variant={c.id === clip.id ? "default" : "secondary"} aria-pressed={c.id === clip.id} onClick={() => choose(c)}>
            {c.label}
          </Button>
        ))}
      </div>

      <label className="grid gap-1">
        <span className="text-sm text-muted-foreground">The bot asked</span>
        <select value={asked} onChange={(e) => ask(e.target.value)}
          className="w-full truncate rounded-md border border-input bg-surface px-3 py-2 text-lg font-semibold outline-none focus-visible:ring-[3px] focus-visible:ring-ring/50">
          {lines.map((l) => <option key={l}>{l}</option>)}
          <option value="">(question not available)</option>
        </select>
      </label>

      <div ref={stage} style={{ "--p": 0 } as React.CSSProperties} className="relative grid gap-3">
        <div className="relative h-24 sm:h-28">
          {pcm && <><Wave pcm={pcm} className="text-input" /><div className="uncover absolute inset-0"><Wave pcm={pcm} className="text-foreground" /></div></>}
        </div>
        <Words words={clip.words} length={length} />
        <LaneRow name="Sound only" reply={sound} end={clip.end} length={length} shown={soundIn} />
        <LaneRow name="Sound and question" reply={question} end={clip.end} length={length} shown={questionIn} />
        <div aria-hidden className="pointer-events-none absolute inset-y-0 w-0.5 rounded bg-foreground/70" style={{ left: "calc(var(--p) * 100%)", opacity: now ? 1 : 0 }} />
      </div>

      <div className="flex flex-wrap items-center gap-x-5 gap-y-3">
        <audio ref={audio} src={src} preload="auto" onPlay={() => setPlaying(true)} onPause={() => setPlaying(false)} onEnded={finish} />
        <Button size="lg" disabled={!pcm} onClick={() => { if (playing) audio.current!.pause(); else { if (done) rewind(); audio.current!.play() } }}>
          {playing ? <PauseIcon /> : done ? <RotateCcwIcon /> : <PlayIcon />}
          {playing ? "Pause" : done ? "Replay" : "Play answer"}
        </Button>
        <Button size="icon-lg" variant="secondary" aria-pressed={aloud} aria-label="Play a note when each bot starts talking" title="A note when each bot starts talking" onClick={() => setAloud(!aloud)}>
          {aloud ? <Volume2Icon /> : <VolumeXIcon />}
        </Button>
        <div role="status" className="min-h-14 flex-1 basis-80">
          <AnimatePresence mode="wait">
            <motion.p key={done ? `${clip.id}${asked}` : "wait"} initial={{ opacity: 0 }} animate={{ opacity: 1 }} exit={{ opacity: 0 }} transition={{ duration: 0.15 }}>
              {done && heard ? (
                <>
                  <strong>{sound === question ? "Both make the same call. The bot " : "Sound only "}{tell(sound, clip)}.</strong>{" "}
                  {sound !== question && <strong>With the question, it {tell(question, clip)}.</strong>}{" "}
                  <span className="text-muted-foreground">{asked === clip.asked ? clip.note : "Same recording, different question. The caller was really answering the first one."}</span>
                </>
              ) : (
                <span className="text-muted-foreground">Press play and listen for the pause. Would you have started talking?</span>
              )}
            </motion.p>
          </AnimatePresence>
        </div>
      </div>
      <Patience {...{ settings, patience, onPatience }} />
      {heard && <p className="text-sm text-muted-foreground">Your browser just scored {seconds(length)} of audio in {heard.took.toFixed(0)} ms. Nothing left this device.</p>}
    </section>
  )
}

function Patience({ settings, patience, onPatience }: { settings: Lanes[]; patience: number; onPatience: (step: number) => void }) {
  const now = settings[patience]
  return (
    <div className="grid gap-x-8 gap-y-3 border-t pt-6 sm:grid-cols-2">
      <label className="grid content-start gap-2">
        <span className="font-semibold">How long may the bot wait?</span>
        <input type="range" min={0} max={settings.length - 1} value={patience} onChange={(e) => onPatience(+e.target.value)}
          aria-valuetext={`up to ${now.most} ms on average`} className="w-full accent-wait" />
        <span className="text-sm text-muted-foreground">Up to {now.most} ms on average. The lanes above move with it.</span>
      </label>
      <dl className="grid gap-2 text-sm">
        <dt className="text-muted-foreground">Pauses cut into on practice calls, provisional</dt>
        {([["Sound only", now.sound.cut], ["Sound and question", now.question.cut]] as const).map(([name, cut]) => (
          <dd key={name} className="grid grid-cols-[9rem_1fr_3.5rem] items-center gap-2">
            <span>{name}</span>
            <motion.span className="h-3 rounded-r-[4px] bg-cut" initial={false} animate={{ width: `${cut}%` }} transition={{ type: "spring", stiffness: 300, damping: 32 }} />
            <span className="text-right font-semibold tabular-nums">{cut.toFixed(0)}%</span>
          </dd>
        ))}
      </dl>
    </div>
  )
}
