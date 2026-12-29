"""Run the frozen trunk over Harper Valley caller audio. Usage: listen_harper.py DATA AUDIO TRUNK.pt OUT.npz train|dev

One row per pause or end and per 20 ms step from 200 to 980 ms of quiet, using only audio already heard.
"""
import json, sys, wave
from multiprocessing import Pool
from pathlib import Path
import numpy as np, torch
from scipy.signal import resample_poly
sys.path.insert(0, str(Path(__file__).parent.parent / "evaluation"))
import replay, split
from features import FRAME, LogMel
from model import Trunk

STEPS = range(200, 1000, 20)
# The caller and agent files of these calls are swapped at the source (found with check_tracks.py).
SWAPPED = set("""bd91fb7fe6ee488c 6eba8f858f7f44ca 0bf0d8398c574373 0cae8d624dc04b47 c031f167796f43b2 9de64546b2d84e71
9c3702da3ddb4c1f b24554b7ce5e4ae5 92795c5b89914372 6d0daf13fc224e0d c5df21a0ebbe42e2""".split())


def pcm(role, sid):
    w = wave.open(f"{AUDIO}/data/audio/{role}/{sid}.wav")
    return np.frombuffer(w.readframes(-1), "<i2").astype(np.float32) / 32768


def caller(sid):
    """16 kHz caller audio, delayed 20 samples so the resampler never uses a later sample."""
    x = pcm("caller", sid)
    if sid in SWAPPED:
        y = pcm("agent", sid)                       # starts late; both files end together
        x = np.pad(y, (len(x) - len(y), 0))
    return np.pad(resample_poly(x, 2, 1), (20, 0))[:2 * len(x)].astype(np.float32)


@torch.no_grad()
def listen(a):
    x = caller(a.sid)[16 * a.origin:16 * (a.end + 1000)]
    out, h, _ = NET(FE(torch.from_numpy(x[:len(x) // FRAME * FRAME])[None]))
    rows = []
    for k, (s, r) in enumerate(a.pauses + [(a.end, None)]):
        for d in STEPS:
            if r is not None and s + d >= r and d > 200: break
            i = (s + d - a.origin) // 20 - 1        # last frame that has fully arrived
            if i >= out.shape[1]: break
            rows.append((k, d, *out[0, i].tolist(), h[0, i].numpy()))
    return rows


if __name__ == "__main__":
    DATA, AUDIO, trunk, out, fold = sys.argv[1:]
    torch.set_num_threads(1)
    FE, NET = LogMel(), Trunk().eval()
    NET.load_state_dict(torch.load(trunk))
    answers, _ = replay.load(DATA, getattr(split, fold.upper()))
    with Pool(4) as p: got = p.map(listen, answers, chunksize=8)
    flat = [(i, *r) for i, rows in enumerate(got) for r in rows]
    np.savez(out, turn=[r[0] for r in flat], pause=[r[1] for r in flat], ms=[r[2] for r in flat],
             speech=[r[3] for r in flat], end=[r[4] for r in flat], h=np.stack([r[5] for r in flat]))
    print(fold, len(answers), "answers", len(flat), "steps")
