"""Fit the question branch and its simpler rivals on frozen trunk output. Usage: fit_question.py DATA WORK QUESTION.pt

Rivals: B adds one number when the question asks for a field, D also sees elapsed time, P is the question without the
sound, C is all of Q but is told the same line for every answer, so Q against C is what the question itself adds.
Settings are chosen by leaving out bot lines inside the training calls, because a visitor can type any line;
development calls are only scored.
Writes WORK/arms-train.npz and WORK/arms-dev.npz with one row of 40 logits per pause or end.
"""
import re, sys, zlib
from itertools import product
from multiprocessing import Pool
from pathlib import Path
import numpy as np, torch, torch.nn.functional as F
from torch import nn
sys.path.insert(0, str(Path(__file__).parent.parent / "evaluation"))
import replay, split
from model import Adapter, Question
from words import Words

DROP, WORD_DROP, FOLDS = .2, .3, 5
SAME = 0           # the word pieces of one fixed line, set in main


class Fold:
    def __init__(s, data, work, name, words):
        s.answers, _ = replay.load(data, getattr(split, name.upper()))
        z = np.load(work / f"heard-{name}.npz")
        s.turn, s.pause, s.step = z["turn"], z["pause"], (z["ms"] - 200) // 20
        s.z, s.h = torch.tensor(z["end"], dtype=torch.float32), torch.tensor(z["h"])
        a = [s.answers[i] for i in s.turn]
        s.y = torch.tensor([float(k == len(x.pauses)) for x, k in zip(a, s.pause)])
        s.flag = torch.tensor([float(x.flagged) for x in a])
        s.time = torch.tensor([((x.pauses + [(x.end, 0)])[k][0] - x.origin) / 1e4 for x, k in zip(a, s.pause)]) + torch.tensor(s.step) * .002
        text = [" ".join(re.findall("[a-z]+", x.question.lower())) for x in s.answers]
        s.fold = np.array([zlib.crc32(t.encode()) % FOLDS for t in text])[s.turn]     # the same line is always in one fold
        s.ids = torch.tensor([words(x.question) for x in s.answers])
        key = s.turn * 100 + s.pause
        _, s.row, n = np.unique(key, return_inverse=True, return_counts=True)
        s.w = torch.tensor(1 / n[s.row], dtype=torch.float32)          # every pause or end counts once

    def grid(s, logit):
        S = np.full((s.row.max() + 1, 40), -99., np.float32)
        S[s.row, s.step] = logit
        return S


class Arm(nn.Module):
    """A's logit is offset by one learned constant so training calls and Pipecat can differ in base rate."""
    def __init__(self, kind, words):
        super().__init__()
        self.kind, self.base = kind, nn.Parameter(torch.zeros(1))
        if kind in "BD": self.k = nn.Parameter(torch.zeros({"B": 1, "D": 3}[kind]))
        if kind in "PQC": self.ask, self.fix = Question(words.table), Adapter(interact=kind != "P")

    def delta(self, f, i, ids):
        if self.kind == "A": return 0
        if self.kind == "B": return self.k[0] * f.flag[i]
        if self.kind == "D": return self.k[0] * f.flag[i] + self.k[1] * f.time[i] + self.k[2] * f.flag[i] * f.time[i]
        if self.kind == "C": ids = (ids != 0).any(1, keepdim=True) * SAME
        lines, at = torch.unique(torch.as_tensor(f.turn)[i], return_inverse=True)
        return self.fix(f.h[i], self.ask(ids[lines])[at])


def train(kind, f, rows, words, epochs, decay, seed=0):
    torch.manual_seed(seed); rng = np.random.default_rng(seed)
    arm = Arm(kind, words)
    opt = torch.optim.AdamW([p for p in arm.parameters() if p.requires_grad], 3e-3, weight_decay=decay)
    turns, first = np.unique(f.turn[rows], return_index=True)
    of = dict(zip(turns, np.split(rows, first[1:])))
    for _ in range(epochs):
        ids = f.ids * torch.tensor(rng.random(len(f.ids)) > DROP)[:, None]      # one answer in five has no question
        ids = ids * torch.tensor(rng.random(ids.shape) > WORD_DROP)            # and any word may be missing
        for part in np.array_split(rng.permutation(turns), max(len(turns) // 64, 1)):
            i = np.concatenate([of[t] for t in part])
            out = f.z[i] + arm.base + arm.delta(f, i, ids)
            l = (F.binary_cross_entropy_with_logits(out, f.y[i], reduction="none") * f.w[i]).sum() / f.w[i].sum()
            opt.zero_grad(); l.backward(); opt.step()
    return arm.eval()


@torch.no_grad()
def run(arm, f, ids=None):
    i = np.arange(len(f.turn))
    return (f.z + arm.delta(f, i, f.ids if ids is None else ids)).numpy()        # base left out: thresholds absorb it


def left_out(kind, setting, k):
    """Summed loss on fold k of an arm trained on the others."""
    arm, m = train(kind, TR, np.flatnonzero(TR.fold != k), WORDS, *setting), torch.tensor(TR.fold == k)
    with torch.no_grad(): p = torch.tensor(run(arm, TR)) + arm.base
    return (F.binary_cross_entropy_with_logits(p, TR.y, reduction="none") * TR.w)[m].sum().item()


def fit(kind, setting): return train(kind, TR, np.arange(len(TR.turn)), WORDS, *setting).state_dict()


if __name__ == "__main__":
    data, work, out = sys.argv[1], Path(sys.argv[2]), sys.argv[3]
    torch.set_num_threads(1); torch.multiprocessing.set_sharing_strategy("file_system")
    WORDS = Words(work)
    SAME = torch.tensor([WORDS("how can i help you today")])
    TR, DEV = (Fold(data, work, n, WORDS) for n in ("train", "dev"))
    tries = [(k, s) for k in "BDPCQ" for s in (((8, .3), (15, .3), (30, .3), (15, 3)) if k in "PCQ" else ((40, 0),))]
    with Pool(4) as p:
        loss = np.reshape(p.starmap(left_out, [(*t, k) for t, k in product(tries, range(FOLDS))], chunksize=1), (-1, FOLDS)).sum(1) / TR.w.sum().item()
        for t, l in zip(tries, loss): print(*t, "left-out loss", round(l, 4))
        best = [min((l, t) for t, l in zip(tries, loss) if t[0] == k)[1] for k in "BDPCQ"]
        fitted = dict(zip("BDPCQ", p.starmap(fit, best, chunksize=1)))
    arms = {"A": (TR.z.numpy(), DEV.z.numpy())}
    for kind, state in fitted.items():
        arm = Arm(kind, WORDS).eval(); arm.load_state_dict(state)
        arms[kind] = run(arm, TR), run(arm, DEV)
    torch.save(arm.state_dict(), out)
    assert np.array_equal(run(arm, DEV, DEV.ids * 0), DEV.z.numpy()), "no question must equal audio only"
    rng = np.random.default_rng(0)
    for s in range(10):                                                      # QS: some other training line
        arms[f"QS{s}"] = (run(arm, TR, TR.ids[rng.permutation(len(TR.ids))]), run(arm, DEV, TR.ids[rng.permutation(len(TR.ids))[:len(DEV.ids)]]))
    for j, f, n in (0, TR, "train"), (1, DEV, "dev"):
        np.savez_compressed(work / f"arms-{n}.npz", **{k: f.grid(v[j]) for k, v in arms.items()})
