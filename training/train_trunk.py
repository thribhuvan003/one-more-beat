"""Train the audio trunk on Pipecat features. Usage: torchrun --nproc-per-node 4 train_trunk.py FEATURES OUT.pt EPOCHS [START.pt]

With START.pt it carries on from those weights, a quarter as fast, and also hears the Harper Valley training callers.

Two shards that training never sees choose the epoch. One step is 64 clips of similar length, shared by the
processes. A GRU trains many times faster on one thread per process than on one process with many threads.
"""
import math, sys, time
from pathlib import Path
import numpy as np, torch, torch.distributed as dist, torch.nn.functional as F
from model import Trunk

HOLDOUT, BATCH, LR, HARPER = ("00081", "00082"), 64, 2e-3, 5


def load(folder, names):
    clips = []
    for n in names:
        a = {k: np.load(folder / f"{n}.{k}.npy", mmap_mode="r") for k in ("wide", "phone", "y", "s")}
        ends = np.cumsum(np.load(folder / f"{n}.len.npy"))
        clips += [(a, e - l, e) for e, l in zip(ends, np.diff(ends, prepend=0))]
    return clips


def weights(y):
    """Every pause counts once, however long it lasts."""
    w, cut = np.zeros(len(y), np.float32), np.flatnonzero(np.diff(y, prepend=-2, append=-2))
    for a, b in zip(cut, cut[1:]):
        if y[a] >= 0: w[a:b] = 1 / (b - a)
    return w


def batch(clips, band, lead):
    """`lead` frames of the clip's own quiet go in front, because callers do not start talking at once."""
    T = max(e - s + k for (_, s, e), k in zip(clips, lead))
    x, y = np.zeros((len(clips), T, 128), np.float32), np.zeros((3, len(clips), T), np.float32)
    m = np.zeros((len(clips), T), np.float32)
    for i, ((a, s, e), b, k) in enumerate(zip(clips, band, lead)):
        n = k + e - s
        x[i, :k], x[i, k:n], y[0, i, k:n], m[i, :n] = a[b][e - 1 - np.arange(k) % 40], a[b][s:e], a["s"][s:e], 1
        lab = a["y"][s:e]
        y[1, i, k:n], y[2, i, k:n] = lab > 0, weights(lab)
    return map(torch.from_numpy, (x, y, m))


def loss(net, x, y, m):
    out, _, _ = net(x)
    say = F.binary_cross_entropy_with_logits(out[..., 0], y[0], m, reduction="sum") / m.sum()
    end = F.binary_cross_entropy_with_logits(out[..., 1], y[1], y[2], reduction="sum") / y[2].sum()
    return say, end, out


def auc(p, y):
    r = np.empty(len(p)); r[np.argsort(p)] = np.arange(len(p))
    n = y.sum()
    return (r[y == 1].sum() - n * (n - 1) / 2) / (n * (len(y) - n))


@torch.no_grad()
def check(net, clips):
    net.eval(); res = {}
    for band in "wide", "phone":
        P, Y, L = [], [], []
        for i in range(0, len(clips), BATCH):
            c = clips[i:i + BATCH]
            x, y, m = batch(c, [band] * len(c), [0] * len(c))
            _, e, out = loss(net, x, y, m)
            L.append(e.item())
            for (a, s, t), p in zip(c, out[..., 1].numpy()):
                lab = a["y"][s:t]
                at = np.flatnonzero((lab >= 0) & (np.r_[-1, lab[:-1]] < 0)) + 5   # 200 ms into each pause
                at = at[at < len(lab)]; at = at[lab[at] >= 0]
                P.extend(p[at]); Y.extend(lab[at])
        P, Y = np.array(P), np.array(Y)
        res[band] = round(float(np.mean(L)), 4), round(float(auc(P, Y)), 4), len(Y)
    net.train(); return res


def share_gradients(net):
    flat = torch.cat([p.grad.flatten() for p in net.parameters()])
    dist.all_reduce(flat)
    i = 0
    for p in net.parameters():
        p.grad.copy_(flat[i:i + p.numel()].view_as(p) / dist.get_world_size())
        i += p.numel()


if __name__ == "__main__":
    folder, out, epochs, start = Path(sys.argv[1]), sys.argv[2], int(sys.argv[3]), sys.argv[4:]
    dist.init_process_group("gloo"); rank, world = dist.get_rank(), dist.get_world_size()
    torch.set_num_threads(1); torch.manual_seed(0); rng = np.random.default_rng(0)
    log = print if rank == 0 else lambda *a, **k: None
    names = sorted(p.stem for p in folder.glob("*.done"))
    train, held = load(folder, [n for n in names if n not in HOLDOUT]), load(folder, HOLDOUT)
    if start: train += load(folder, ["harper"]) * HARPER
    net = Trunk()
    some = np.concatenate([a[b][s:e] for a, s, e in train[::50] for b in ("wide", "phone")]).astype(np.float32)
    net.mean[:], net.std[:] = torch.tensor(some.mean(0)), torch.tensor(some.std(0) + 1e-5)
    if start: net.load_state_dict(torch.load(start[0]))
    opt = torch.optim.AdamW(net.parameters(), LR / 4 if start else LR, weight_decay=.01)
    steps = epochs * (len(train) // BATCH)
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda i: min(i / 200, 1) * (.5 + .5 * math.cos(math.pi * min(i / steps, 1))))
    log(len(train), "train clips", len(held), "held out", sum(p.numel() for p in net.parameters()), "weights", flush=True)
    best = 9
    for ep in range(epochs):
        t0, tot = time.time(), np.zeros(2)
        order = sorted(range(len(train)), key=lambda i: train[i][2] - train[i][1] + rng.uniform(-25, 25))
        groups = [order[i:i + BATCH] for i in range(0, len(order) - BATCH + 1, BATCH)]
        rng.shuffle(groups)
        for i, g in enumerate(groups):
            band, loud = rng.choice(["wide", "phone"], BATCH), torch.tensor(rng.normal(0, .7, BATCH), dtype=torch.float32)
            lead = rng.integers(0, 75, BATCH) * rng.integers(0, 2, BATCH)
            x, y, m = batch([train[j] for j in g[rank::world]], band[rank::world], lead[rank::world])
            say, end, _ = loss(net, x + loud[rank::world, None, None], y, m)
            opt.zero_grad(); (say + end).backward(); share_gradients(net)
            torch.nn.utils.clip_grad_norm_(net.parameters(), 1); opt.step(); sched.step()
            tot += say.item(), end.item()
            if i % 100 == 99: log(ep, i + 1, len(groups), tot / (i + 1), round(time.time() - t0), flush=True)
        if rank == 0:
            r = check(net, held); score = r["wide"][0] + r["phone"][0]
            log("epoch", ep, tot / len(groups), r, round(time.time() - t0), flush=True)
            if score < best: best = score; torch.save(net.state_dict(), out)
