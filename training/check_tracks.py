"""Which Harper Valley calls have caller and agent WAVs swapped? Usage: check_tracks.py TRANSCRIPTS AUDIO < call_ids

Compares each track's loudness with each role's word times and keeps the better match over lags up to 3 s.
"""
import json, sys, wave
from pathlib import Path
import numpy as np


def loud(path):
    x = np.frombuffer(wave.open(str(path)).readframes(-1), "<i2").astype(float)
    n = len(x) // 160
    return np.log10(np.sqrt((x[:n * 160].reshape(n, 160) ** 2).mean(1)) + 1)


def words(segs, role, n):
    m = np.zeros(n + 500)
    for g in segs:
        if g["speaker_role"] != role: continue
        for o, d in zip(g.get("word_offsets_ms") or [], g.get("word_durations_ms") or []):
            a = (g["offset_ms"] + o) // 20
            m[a:a + max(d // 20, 1)] = 1
    return m


def match(e, m):
    best = -1
    for lag in range(-150, 151, 2):
        a, b = m[max(-lag, 0):], e[max(lag, 0):]
        n = min(len(a), len(b))
        if a[:n].std() > 0: best = max(best, np.corrcoef(a[:n], b[:n])[0, 1])
    return best


if __name__ == "__main__":
    text, audio = map(Path, sys.argv[1:3])
    for sid in sys.stdin.read().split():
        e = loud(audio / "caller" / f"{sid}.wav")
        segs = json.loads((text / f"{sid}.json").read_text())
        c, a = (match(e, words(segs, r, len(e))) for r in ("caller", "agent"))
        print(sid, "swapped" if a > c else "ok", round(c, 2), round(a, 2))
