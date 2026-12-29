"""Fit the question branch and its simpler rivals on frozen trunk output. Usage: fit_question.py DATA WORK QUESTION.pt

Rivals: B adds one number when the question asks for a field, D also sees elapsed time, P is the question without the
sound, C is all of Q but is told the same line for every answer, so Q against C is what the question itself adds.
Settings are chosen by leaving out callers inside the training calls; development calls are only scored.
Writes WORK/arms-train.npz and WORK/arms-dev.npz with one row of 40 logits per pause or end.
"""
import sys
from pathlib import Path
import numpy as np, torch, torch.nn.functional as F
from torch import nn
sys.path.insert(0, str(Path(__file__).parent.parent / "evaluation"))
import replay, split
from model import Adapter, Question
from words import Words

DROP, FOLDS = .2, 5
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
        s.caller = np.array([x.caller for x in a])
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


if __name__ == "__main__":
    data, work, out = sys.argv[1], Path(sys.argv[2]), sys.argv[3]
    torch.set_num_threads(1)
    words = Words(work)
    tr, dev = (Fold(data, work, n, words) for n in ("train", "dev"))
    SAME = torch.tensor([words("how can i help you today")])
    group = tr.caller % FOLDS
    arms = {"A": (tr.z.numpy(), dev.z.numpy())}
    for kind in "BDPCQ":
        best = (9,)
        for epochs, decay in ((5, .01), (15, .01), (15, .3), (40, .3)) if kind in "PCQ" else ((40, 0),):
            loss = 0
            for k in range(FOLDS):
                arm = train(kind, tr, np.flatnonzero(group != k), words, epochs, decay)
                with torch.no_grad(): p = torch.tensor(run(arm, tr)) + arm.base
                m = torch.tensor(group == k)
                loss += (F.binary_cross_entropy_with_logits(p, tr.y, reduction="none") * tr.w)[m].sum().item()
            loss /= tr.w.sum().item()
            print(kind, epochs, decay, "left-out loss", round(loss, 4), flush=True)
            best = min(best, (loss, epochs, decay))
        arm = train(kind, tr, np.arange(len(tr.turn)), words, *best[1:])
        arms[kind] = run(arm, tr), run(arm, dev)
        if kind == "Q":
            torch.save(arm.state_dict(), out)
            assert np.array_equal(run(arm, dev, dev.ids * 0), dev.z.numpy()), "no question must equal audio only"
            rng = np.random.default_rng(0)
            for s in range(10):                                              # QS: some other training line
                arms[f"QS{s}"] = (run(arm, tr, tr.ids[rng.permutation(len(tr.ids))]),
                                  run(arm, dev, tr.ids[rng.permutation(len(tr.ids))[:len(dev.ids)]]))
    for j, f, n in (0, tr, "train"), (1, dev, "dev"):
        np.savez_compressed(work / f"arms-{n}.npz", **{k: f.grid(v[j]) for k, v in arms.items()})
