import { AnimatePresence, motion, useReducedMotion } from "motion/react"
import { PauseIcon, PlayIcon, RotateCcwIcon } from "lucide-react"
import { useEffect, useMemo, useRef, useState } from "react"
import { Button } from "@/components/ui/button"
import { decide, loadWav, type Engine, type Lanes } from "@/engine/client"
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

export function Demo({ engine, lanes, clips }: { engine: Engine; lanes: Lanes; clips: Clip[] }) {
  const [clip, setClip] = useState(clips[0])
  const [asked, setAsked] = useState(clip.asked)
  const [loaded, setLoaded] = useState<{ id: string; pcm: Float32Array }>()
  const [playing, setPlaying] = useState(false)
  const [now, setNow] = useState(0) // coarse clock for text and markers; the playhead itself is a CSS variable
  const audio = useRef<HTMLAudioElement>(null), stage = useRef<HTMLDivElement>(null)
  const calm = useReducedMotion()
  const src = `${import.meta.env.BASE_URL}samples/${clip.id}.wav`
  const pcm = loaded?.id === clip.id ? loaded.pcm : undefined
  const result = useMemo(() => pcm && decide(engine, lanes, asked, pcm), [engine, lanes, asked, pcm])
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
      setNow(Math.floor(ms / 20) * 20)
      frame = requestAnimationFrame(tick)
    }
    tick()
    return () => cancelAnimationFrame(frame)
  }, [playing, length, calm])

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
  const [sound, question] = [result?.sound[0], result?.question[0]]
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
        <LaneRow name="Sound only" reply={sound} end={clip.end} length={length} shown={sound !== undefined && now >= sound} />
        <LaneRow name="Sound and question" reply={question} end={clip.end} length={length} shown={question !== undefined && now >= question} />
        <div aria-hidden className="pointer-events-none absolute inset-y-0 w-0.5 rounded bg-foreground/70" style={{ left: "calc(var(--p) * 100%)" }} />
      </div>

      <div className="flex flex-wrap items-center gap-x-5 gap-y-3">
        <audio ref={audio} src={src} preload="auto" onPlay={() => setPlaying(true)} onPause={() => setPlaying(false)} onEnded={finish} />
        <Button size="lg" disabled={!pcm} onClick={() => { if (playing) audio.current!.pause(); else { if (done) rewind(); audio.current!.play() } }}>
          {playing ? <PauseIcon /> : done ? <RotateCcwIcon /> : <PlayIcon />}
          {playing ? "Pause" : done ? "Replay" : "Play answer"}
        </Button>
        <div role="status" className="min-h-14 flex-1 basis-80">
          <AnimatePresence mode="wait">
            <motion.p key={done ? `${clip.id}${asked}` : "wait"} initial={{ opacity: 0 }} animate={{ opacity: 1 }} exit={{ opacity: 0 }} transition={{ duration: 0.15 }}>
              {done && result ? (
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
      {result && <p className="text-sm text-muted-foreground">Your browser just scored {seconds(length)} of audio in {result.took.toFixed(0)} ms. Nothing left this device.</p>}
    </section>
  )
}
