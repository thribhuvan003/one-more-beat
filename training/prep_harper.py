"""Harper Valley training answers as one more shard for train_trunk.py. Usage: prep_harper.py DATA AUDIO FEATURES

Same labels as prep_pipecat.py: Silero marks speech, quiet inside an answer means "will continue". The transcript is
used only to find where each answer starts and ends. Training callers only.
"""
import sys
from multiprocessing import Pool
from pathlib import Path
import numpy as np, torch
import listen_harper as lh
import replay, split
from features import FRAME, LogMel
from prep_pipecat import labels, speech


@torch.no_grad()
def answer(a):
    x = lh.caller(a.sid)[16 * a.origin:16 * (a.end + (0 if a.censored else 1000))]
    x = x[:len(x) // FRAME * FRAME]
    lab = labels(speech(x), True)
    return lab and (LogMel()(torch.from_numpy(x)[None])[0].numpy().astype(np.float16), *lab)


if __name__ == "__main__":
    lh.DATA, lh.AUDIO, out = sys.argv[1:]
    with Pool(4) as p: got = [g for g in p.map(answer, replay.load(lh.DATA, split.TRAIN)[0], chunksize=8) if g]
    x, y, s = zip(*got)
    for k, v in dict(wide=x, phone=x, y=y, s=s).items(): np.save(f"{out}/harper.{k}.npy", np.concatenate(v))
    np.save(f"{out}/harper.len.npy", [len(v) for v in y])
    print(len(got), "answers", sum(map(len, y)) / 50, "seconds")
