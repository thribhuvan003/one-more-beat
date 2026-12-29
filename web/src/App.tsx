import { useEffect, useState } from "react"
import { Ask } from "@/Ask"
import { Button } from "@/components/ui/button"
import { Demo, type Clip } from "@/Demo"
import { loadEngine } from "@/engine/client"
import { Microphone } from "@/Microphone"
import { Results } from "@/Results"

const SOURCE = "https://github.com/thribhuvan003/one-more-beat"
type Ready = Awaited<ReturnType<typeof loadEngine>> & { clips: Clip[] }

export function App() {
  const [ready, setReady] = useState<Ready>()
  const [failed, setFailed] = useState(false)
  const [patience, setPatience] = useState(0)

  function load() {
    setFailed(false)
    Promise.all([loadEngine(), fetch(`${import.meta.env.BASE_URL}samples/clips.json`).then((r) => r.json())])
      .then(([engine, clips]) => setReady({ ...engine, clips }), () => setFailed(true))
  }
  useEffect(load, [])

  return (
    <div className="mx-auto grid max-w-5xl gap-10 px-5 py-6 sm:px-8">
      <header className="flex flex-wrap items-center justify-between gap-x-8 gap-y-2">
        <span className="font-semibold">One More Beat</span>
        <nav className="flex gap-6 text-muted-foreground [&_a:hover]:text-foreground">
          <a href="#how">How it works</a><a href="#results">Results</a><a href="#ask">Ask</a><a href={SOURCE}>Source</a>
        </nav>
      </header>
      <main className="grid gap-20">
        <div className="grid gap-8">
          <div className="grid gap-3">
            <h1 className="text-4xl font-bold tracking-tight text-balance sm:text-5xl">Would you interrupt here?</h1>
            <p className="max-w-[60ch] text-lg text-muted-foreground">
              A caller reads out a number and stops to look at the card. Is that the end? Listen, and see when two bots would start talking: one that only hears the voice, and one that remembers what it just asked.
            </p>
          </div>
          {ready ? <Demo engine={ready.engine} clips={ready.clips} settings={ready.settings} patience={patience} onPatience={setPatience} /> : (
            <div role="status" className="grid min-h-96 place-content-center gap-4 rounded-xl border bg-surface p-8 text-center text-muted-foreground">
              {failed ? <>The model couldn’t load.<Button onClick={load}>Retry</Button></> : "Loading the model on this device…"}
            </div>
          )}
        </div>
        {ready && <Microphone make={ready.make} lanes={ready.settings[patience]} />}
        <section id="how" className="grid gap-5">
          <h2>How it works</h2>
          <p className="max-w-prose text-muted-foreground">
            The audio goes through one small network, once. That gives the sound-only answer. The bot’s last line becomes 32 numbers that nudge the same score, so the two lanes differ only by the question. With no question the nudge is exactly zero.
          </p>
          <img src={`${import.meta.env.BASE_URL}architecture.png`} width={1500} height={890} loading="lazy" className="h-auto w-full rounded-xl border bg-white"
            alt="Architecture: caller audio passes through a log-mel step and an audio trunk to the sound-only score. The bot’s last line becomes a question vector that corrects that score for the second lane." />
        </section>
        <Results make={ready?.make} />
        {ready && <Ask embed={ready.embed} />}
      </main>
      <footer className="mt-10 border-t py-8 text-sm text-muted-foreground [&_a]:underline">
        <p className="max-w-prose">
          Recordings: <a href="https://github.com/cricketclub/gridspace-stanford-harper-valley">Gridspace-Stanford Harper Valley</a>, CC BY 4.0, simulated bank calls with made-up details, cut and resampled. Built on <a href="https://github.com/sshah03/CueLight">CueLight</a>, <a href="https://github.com/pipecat-ai/smart-turn">Pipecat Smart Turn</a> data, <a href="https://github.com/MinishLab/model2vec">Model2Vec</a> and <a href="https://github.com/snakers4/silero-vad">Silero VAD</a>. Full list in <a href={`${SOURCE}/blob/main/NOTICE`}>NOTICE</a>.
        </p>
      </footer>
    </div>
  )
}
