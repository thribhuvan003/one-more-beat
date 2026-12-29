"""Look for the same recording, or a shifted piece of it, in both training and development. Usage: near_duplicates.py DATA AUDIO

Works like a music finder: each loud spot in the spectrum is paired with the next few, and two calls that share many
pairs at one time shift may contain the same sound. Their waveforms are then compared, because line noise that ticks at
the same rate also gives many pairs. A training call copied into itself with a shift is the positive control.
"""
import sys
from collections import Counter, defaultdict
from multiprocessing import Pool
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path(__file__).parent.parent / "training"))
import listen_harper as lh
import split
from scipy.ndimage import maximum_filter
from scipy.signal import stft

ENOUGH = 40


def marks(x):
    """{(frequency, next frequency, steps between): [time]} in 16 ms steps."""
    s = np.log(np.abs(stft(x, 8000, nperseg=512, noverlap=384)[2])[6:] + 1e-4)       # below 100 Hz two calls can share a hum
    t, f = np.nonzero(((s == maximum_filter(s, (21, 15))) & (s > np.quantile(s, .9))).T)
    out = defaultdict(list)
    for i in range(len(t)):
        for j in range(i + 1, min(i + 5, len(t))):
            if 0 < t[j] - t[i] < 64: out[f[i], f[j], t[j] - t[i]].append(t[i])
    return out


def call(sid): return marks(lh.caller(sid)[::2])


def same_wave(a, b, shift):
    """Best match (0 to 1) of any second of a with b at that shift, give or take 25 ms."""
    x, y, best = lh.caller(a)[::2], lh.caller(b)[::2], 0
    for i in range(max(0, 200 - shift), min(len(x), len(y) - shift - 200) - 8000, 8000):
        u, v = np.diff(x[i:i + 8001]), np.diff(y[i + shift - 200:i + shift + 8201])      # no constant offset
        if len(u) < 8000 or u.std() < 5e-4: continue                                     # nothing but line noise
        size = np.sqrt(np.convolve(v * v, np.ones(8000), "valid") * (u @ u))
        best = max(best, np.abs(np.correlate(v, u, "valid") / (size + 1e-6)).max())
    return round(float(best), 2)


def shared(index, m):
    """Largest number of pairs that one other call shares at a single time shift."""
    hits = Counter((other, u - t) for k, ts in m.items() for t in ts for other, u in index.get(k, ()))
    return hits.most_common(1)[0] if hits else ((None, 0), 0)


if __name__ == "__main__":
    lh.DATA, lh.AUDIO = sys.argv[1:]
    fold = split.read_locked()
    train, dev = ([s for s, k in fold.items() if k == want] for want in (split.TRAIN, split.DEV))
    with Pool(2) as p: got = dict(zip(train + dev, p.map(call, train + dev, chunksize=8)))
    index = defaultdict(list)
    for s in train:
        for k, ts in got[s].items(): index[k] += [(s, t) for t in ts]
    control = shared(index, marks(lh.caller(train[0])[::2][8000 * 5 + 77:8000 * 15]))
    print("control, 10 s cut from a training call:", control)
    found = sorted(((n, d, s, int(k) * 128) for d in dev for (s, k), n in [shared(index, got[d])]), reverse=True)
    print("highest counts between development and training:", found[:5])
    print("pairs, development call, training call, shift, waveform match (1 is a copy)")
    for n, d, s, shift in found:
        if n >= ENOUGH: print(n, d, s, shift, same_wave(d, s, shift))
    assert control[0][0] == train[0] and control[1] >= ENOUGH, "the search missed a known copy"
