import { motion } from "motion/react"
import { useMemo } from "react"
import { cn } from "@/lib/utils"

const BARS = 240
const REPLY_MS = 1400 // how long the bot's reply is drawn

export type Word = [text: string, start: number, end: number]

/** Loudness per bar, scaled so quiet phone audio is still visible. */
function bars(pcm: Float32Array) {
  const n = Math.floor(pcm.length / BARS)
  const rms = Array.from({ length: BARS }, (_, i) => {
    let s = 0
    for (let j = i * n; j < (i + 1) * n; j++) s += pcm[j] ** 2
    return Math.sqrt(s / n)
  })
  const top = Math.max(...rms, 1e-4)
  return rms.map((v) => Math.max(0.03, (v / top) ** 0.7))
}

export function Wave({ pcm, className }: { pcm: Float32Array; className?: string }) {
  const heights = useMemo(() => bars(pcm), [pcm])
  const path = heights.map((h, i) => `M${i + 0.5} ${50 - h * 48}V${50 + h * 48}`).join("")
  return (
    <svg viewBox={`0 0 ${BARS} 100`} preserveAspectRatio="none" aria-hidden className={cn("absolute inset-0 size-full", className)}>
      <path d={path} stroke="currentColor" strokeWidth={2.5} strokeLinecap="round" vectorEffect="non-scaling-stroke" />
    </svg>
  )
}

export function Words({ words, length }: { words: Word[]; length: number }) {
  return (
    <p className="relative h-7 text-sm text-muted-foreground max-sm:hidden" aria-hidden>
      {words.map(([text, start], i) => (
        <span key={i} className="absolute whitespace-nowrap" style={{ left: `${(start / length) * 100}%` }}>{text}</span>
      ))}
    </p>
  )
}

/** One policy: a waiting line that ends where the bot starts talking. */
export function LaneRow({ name, reply, end, length, shown }: {
  name: string; reply?: number; end: number; length: number; shown: boolean
}) {
  const early = reply !== undefined && reply < end
  const at = ((reply ?? length) / length) * 100
  return (
    <div className="grid gap-1">
      <span className="text-sm font-semibold">{name}</span>
      <div className="relative h-9 overflow-hidden rounded-md bg-secondary/60">
        <div className="uncover absolute inset-0">
          <div className="absolute top-1/2 left-0 h-0.5 -translate-y-1/2 bg-wait" style={{ width: `${at}%` }} />
        </div>
        {reply !== undefined && shown && (
          <motion.div
            initial={{ opacity: 0, scaleX: 0.2 }} animate={{ opacity: 1, scaleX: 1 }}
            transition={{ type: "spring", stiffness: 420, damping: 30 }}
            className={cn("absolute inset-y-1 flex origin-left items-center rounded-[4px] px-2 text-sm font-semibold whitespace-nowrap text-white",
              early ? "bg-cut" : "bg-wait")}
            style={{ left: `${at}%`, minWidth: `${(REPLY_MS / length) * 100}%`, ...(at > 72 && { left: "auto", right: 0 }) }}
          >
            {early ? "Cuts in" : "Replies"}
          </motion.div>
        )}
      </div>
    </div>
  )
}
