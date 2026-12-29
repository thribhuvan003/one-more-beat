"""Cut demo recordings from development calls. Usage: make_clips.py DATA AUDIO OUT_DIR < training/picks.json

picks: [{"id", "label", "note", "sid", "answer"}], where answer counts the kept answers of that call from 0.
"""
import json, sys, wave
from pathlib import Path
import numpy as np
import listen_harper as lh
import replay, split


def spoken(sid, start, end):
    """Caller words inside the answer: what a person transcribed, spread over the machine's word times."""
    out = []
    for s in json.loads(Path(lh.DATA, "data/transcript", f"{sid}.json").read_text()):
        t = s["offset_ms"]
        if s["speaker_role"] != "caller" or not start <= t < end: continue
        said, off = s["human_transcript"].split(), s["word_offsets_ms"]
        dur = s["word_durations_ms"]
        if len(said) != len(off): said = s["transcript"].split()
        assert len(said) == len(off), (sid, said, len(off))
        out += [[w, t + o - start, t + o + d - start] for w, o, d in zip(said, off, dur)]
    return out


if __name__ == "__main__":
    lh.DATA, lh.AUDIO, out = sys.argv[1], sys.argv[2], Path(sys.argv[3])
    answers, _ = replay.load(lh.DATA, split.DEV)
    clips = []
    for p in json.load(sys.stdin):
        a = [a for a in answers if a.sid == p["sid"]][p["answer"]]
        first = min([w[1] for w in spoken(a.sid, a.origin, a.end)])
        start = a.origin + max(0, (first - 600) // 20 * 20)
        x = lh.caller(a.sid)[16 * start:16 * (a.end + 1600)]
        with wave.open(str(out / f"{p['id']}.wav"), "wb") as w:
            w.setparams((1, 2, 16000, 0, "NONE", None)); w.writeframes((x * 32767).round().astype("<i2").tobytes())
        clips.append({"id": p["id"], "label": p["label"], "asked": p.get("asked") or a.question.capitalize() + "?", "note": p["note"], "end": a.end - start,
                      "words": spoken(a.sid, start, a.end)})
    (out / "clips.json").write_text(json.dumps(clips, ensure_ascii=False, indent=1))
