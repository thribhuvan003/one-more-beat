"""Pipecat shards -> features and frame labels. Usage: prep_pipecat.py RAW_DIR OUT_DIR WORKER N_WORKERS

English clips only. Each clip is stored twice: wideband, and as a phone line would carry it (8 kHz, mu-law).
Speech labels come from Silero VAD. The clip-level label (finished or not) applies only after the last word.
Every quiet stretch of 200 ms or more inside a clip is a real pause the speaker continued after.
"""
import io, os, sys, time
from pathlib import Path
import numpy as np, onnxruntime as ort, pyarrow.parquet as pq, soundfile as sf, torch
from scipy.signal import resample_poly
import silero_vad
from features import LogMel, FRAME

MAX_S, TAIL_S = 10, 1.0
torch.set_num_threads(1)
fe = LogMel()
opt = ort.SessionOptions(); opt.intra_op_num_threads = 1
vad = ort.InferenceSession(str(Path(silero_vad.__file__).parent / "data/silero_vad_16k_op15.onnx"), opt)


def speech(x):
    """Silero speech probability per 20 ms frame."""
    n = len(x) // 512
    state, ctx, p = np.zeros((2, 1, 128), np.float32), np.zeros(64, np.float32), []
    for i in range(n):
        c = x[i * 512:(i + 1) * 512]
        o, state = vad.run(None, {"input": np.concatenate([ctx, c])[None], "state": state, "sr": np.array(16000)})
        ctx = c[-64:]; p.append(o[0, 0])
    at = np.minimum((np.arange(len(x) // FRAME) * FRAME + FRAME // 2) // 512, n - 1)
    return np.array(p)[at]


def phone(x, rng):
    y = resample_poly(x, 1, 2)
    y = np.sign(y) * np.log1p(255 * np.abs(y).clip(0, 1)) / np.log(256)
    y = np.round(y * 127) / 127
    y = np.sign(y) * (256 ** np.abs(y) - 1) / 255
    return resample_poly(y, 2, 1)[:len(x)].astype(np.float32)


def labels(sp, done):
    """-1 unknown, 0 will continue, 1 finished; and speech 0/1. Quiet runs under 100 ms are not pauses."""
    y = np.full(len(sp), -1, np.int8)
    on = sp > .5
    idx = np.flatnonzero(on)
    if len(idx) < 5: return None
    last = idx[-1]
    q, i = ~on, idx[0]
    while i < last:
        if q[i]:
            j = i
            while q[j]: j += 1
            if j - i >= 10: y[i + 5:j] = 0
            i = j
        i += 1
    y[last + 6:] = int(done)
    return y, on.astype(np.int8)


def clip(raw, done, rng):
    x, sr = sf.read(io.BytesIO(raw), dtype="float32")
    if x.ndim > 1: x = x.mean(1)
    assert sr == 16000
    x = x[-MAX_S * sr:]
    # Same kind of tail for both classes: the clip's own quietest 100 ms, looped at random offsets.
    k = 1600
    if len(x) < 4 * k: return None
    e = np.convolve(x ** 2, np.ones(k), "valid")[::160]
    bed = x[np.argmin(e) * 160:][:k]
    tail = np.concatenate([bed[::(-1) ** i] for i in range(int(TAIL_S * sr / k) + 1)])
    x = np.concatenate([x, tail])
    x = x[:len(x) // FRAME * FRAME] * 10 ** (rng.uniform(-12, 6) / 20)
    x = x.clip(-1, 1)
    lab = labels(speech(x), done)
    if lab is None: return None
    with torch.no_grad():
        f = [fe(torch.from_numpy(v)[None])[0].numpy().astype(np.float16) for v in (x, phone(x, rng))]
    return f, lab


if __name__ == "__main__":
    raw, out, w, n = Path(sys.argv[1]), Path(sys.argv[2]), int(sys.argv[3]), int(sys.argv[4])
    for i in range(w, 83, n):
        name = f"{i:05d}"
        src = raw / f"{name}.parquet"
        if (out / f"{name}.done").exists(): continue
        while not src.exists():
            time.sleep(1)
        rng, F0, F1, Y, S, L, D = np.random.default_rng(i), [], [], [], [], [], []
        t0 = time.time()
        for b in pq.ParquetFile(src).iter_batches(64, columns=["audio", "language", "endpoint_bool", "dataset"]):
            for r in b.to_pylist():
                if r["language"] != "eng": continue
                c = clip(r["audio"]["bytes"], r["endpoint_bool"], rng)
                if c is None: continue
                (a, p), (y, s) = c
                F0.append(a); F1.append(p); Y.append(y); S.append(s); L.append(len(y)); D.append(r["dataset"])
        for k, v in dict(wide=F0, phone=F1, y=Y, s=S).items(): np.save(out / f"{name}.{k}.npy", np.concatenate(v))
        np.save(out / f"{name}.len.npy", np.array(L)); np.save(out / f"{name}.src.npy", np.array(D))
        (out / f"{name}.done").touch(); src.unlink()
        print(name, len(L), sum(L), round(time.time() - t0), flush=True)
