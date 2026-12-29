"""Smart Turn's own English test clips, scored by our trunk and by Smart Turn v3.2 int8 side by side.

Usage: smart_turn_test.py PARQUET_DIR SMART_TURN.onnx TRUNK.pt OUT.json    (run once, after freeze.py)
Both hear the same clip plus 200 ms of its own quietest sound, and "finished" means a probability above 0.5.
No question exists here, so this tests sound only. The clips come from the same sources as both models' training data.
"""
import io, json, sys
from multiprocessing import Pool
from pathlib import Path
import numpy as np, onnxruntime as ort, pyarrow.parquet as pq, soundfile as sf, torch
sys.path.insert(0, str(Path(__file__).parent.parent / "training"))
from export import rounded
from features import FRAME, LogMel
from model import Trunk

QUIET, WINDOW = 1600, 8 * 16000


def start(smart, trunk):
    global SMART, WHISPER, NET, FE
    from transformers import WhisperFeatureExtractor
    torch.set_num_threads(1)
    opt = ort.SessionOptions(); opt.intra_op_num_threads = 1
    SMART, WHISPER, FE = ort.InferenceSession(smart, opt), WhisperFeatureExtractor(chunk_length=8), LogMel()
    NET = Trunk().eval(); NET.load_state_dict(torch.load(trunk)); rounded(NET)


@torch.no_grad()
def both(raw):
    x, sr = sf.read(io.BytesIO(raw), dtype="float32")
    if x.ndim > 1: x = x.mean(1)
    assert sr == 16000
    if len(x) < 4 * QUIET: return None
    bed = x[np.argmin(np.convolve(x ** 2, np.ones(QUIET), "valid")[::160]) * 160:][:QUIET]
    x = np.concatenate([x, bed, bed[::-1]])[-WINDOW:]
    ours = NET(FE(torch.from_numpy(x[len(x) % FRAME:].copy())[None]))[0][0, -1, 1].sigmoid().item()
    f = WHISPER(np.pad(x, (WINDOW - len(x), 0)), sampling_rate=16000, return_tensors="np", padding="max_length", max_length=WINDOW, truncation=True, do_normalize=True)
    return ours, float(SMART.run(None, {"input_features": f.input_features.astype(np.float32)})[0].ravel()[0])


def shard(path):
    scores, done = [], []
    for b in pq.ParquetFile(path).iter_batches(64, columns=["audio", "language", "endpoint_bool"]):
        for r in b.to_pylist():
            if r["language"] == "eng" and (s := both(r["audio"]["bytes"])): scores.append(s); done.append(r["endpoint_bool"])
    return scores, done


if __name__ == "__main__":
    folder, smart, trunk, out = sys.argv[1:]
    with Pool(4, start, (smart, trunk)) as p: parts = p.map(shard, sorted(Path(folder).glob("*.parquet")), chunksize=1)
    s, y = np.array([v for a, _ in parts for v in a]), np.array([v for _, b in parts for v in b])
    right = (s > .5) == y[:, None]
    pick = np.random.default_rng(0).integers(0, len(y), (2000, len(y)))
    gap = (right[pick, 0].mean(1) - right[pick, 1].mean(1)) * 100
    ranked = lambda v: float((np.searchsorted(np.sort(v[~y]), v[y], "left") + np.searchsorted(np.sort(v[~y]), v[y], "right")).mean() / 2 / (~y).sum())
    report = dict(clips=len(y), finished=int(y.sum()), **{n: dict(accuracy=float(right[:, i].mean()), auc=ranked(s[:, i])) for i, n in enumerate(("one_more_beat", "smart_turn_v3_2_int8"))},
                  accuracy_gap_points=[float(gap.mean()), *map(float, np.percentile(gap, (2.5, 97.5)))])
    Path(out).write_text(json.dumps(report, indent=1)); print(json.dumps(report, indent=1))
