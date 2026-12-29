import { SendIcon } from "lucide-react"
import { motion } from "motion/react"
import { useMemo, useState } from "react"
import { Button } from "@/components/ui/button"
import { facts } from "@/facts"

const SURE = 0.55
const starters = ["What does this do?", "How is it so small?", "Where does it fail?", "Is my voice uploaded?"]

/** Answers come from facts.ts only. The nearest prepared question wins, or it says it does not know. */
export function Ask({ embed }: { embed: (text: string) => Float32Array }) {
  const known = useMemo(() => facts.flatMap((f) => f.asked.map((q) => ({ v: embed(q), answer: f.answer }))), [embed])
  const [log, setLog] = useState<{ q: string; a: string }[]>([])
  const [text, setText] = useState("")

  function ask(q: string) {
    if (!q.trim()) return
    const v = embed(q)
    const [best, a] = known.reduce<[number, string]>((top, k) => {
      const s = k.v.reduce((sum, x, i) => sum + x * v[i], 0)
      return s > top[0] ? [s, k.answer] : top
    }, [-1, ""])
    setLog([...log, { q, a: best >= SURE ? a : "I only know about this project, and I have no answer for that. Try one of the questions below." }])
    setText("")
  }

  return (
    <section id="ask" className="grid gap-5">
      <h2>Ask about the project</h2>
      <p className="max-w-prose text-muted-foreground">Answers are written by hand and matched on this device with the same word vectors the model uses. No chat service is involved.</p>
      <div role="log" aria-label="Questions and answers" className="grid gap-4 empty:hidden">
        {log.map(({ q, a }, i) => (
          <motion.div key={i} initial={{ opacity: 0, y: 6 }} animate={{ opacity: 1, y: 0 }} className="grid gap-2">
            <p className="max-w-[80%] justify-self-end rounded-2xl rounded-br-sm bg-foreground px-4 py-2 text-white">{q}</p>
            <p className="max-w-[80%] justify-self-start rounded-2xl rounded-bl-sm border bg-surface px-4 py-2">{a}</p>
          </motion.div>
        ))}
      </div>
      <div className="flex flex-wrap gap-2">
        {starters.map((q) => <Button key={q} size="sm" variant="secondary" onClick={() => ask(q)}>{q}</Button>)}
      </div>
      <form className="flex gap-2" onSubmit={(e) => { e.preventDefault(); ask(text) }}>
        <input value={text} onChange={(e) => setText(e.target.value)} aria-label="Your question" placeholder="Type a question"
          className="min-w-0 flex-1 rounded-md border border-input bg-surface px-3 py-2 outline-none focus-visible:ring-[3px] focus-visible:ring-ring/50" />
        <Button size="lg" type="submit"><SendIcon />Ask</Button>
      </form>
    </section>
  )
}
