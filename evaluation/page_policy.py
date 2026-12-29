"""Choose and freeze the two policies the page runs. Usage: page_policy.py DATA AUDIO TRUNK.pt QUESTION.pt WORDS_DIR POLICY.json

Unlike compare_arms.py nothing here is told where a pause starts: the model's own speech score decides, so its
mistakes count. Policies are chosen on development calls with the pack's limits. Labels are unaudited.
"""
import json, sys
from functools import cache
from itertools import product
from multiprocessing import Pool
from pathlib import Path
import numpy as np, torch
sys.path.insert(0, str(Path(__file__).parent.parent / "training"))
import listen_harper as lh
import replay, split
from export import shipped
from features import FRAME, LogMel
from words import Words

STEP, LIMIT, ONSET = 20, 1000, 3
WAIT, FLAGGED_WAIT, SCORES = range(200, 301, 20), range(200, 601, 20), 19
BUDGETS, WAITS = range(300, 701, 50), range(200, 701, 50)


@torch.no_grad()
def hear(a):
    x = lh.caller(a.sid)[16 * a.origin:16 * (a.end + 1000)]
    out, h, _ = NET(FE(torch.from_numpy(x[:len(x) // FRAME * FRAME])[None]))
    q = ARM.ask(torch.tensor([WORDS(a.question)]))
    both = out[0, :, 1] + ARM.fix(h[0], q.expand(out.shape[1], -1))
    return quiet_runs(out[0, :, 0].numpy(), out[0, :, 1].numpy(), both.numpy())


def quiet_runs(speaking, *scores):
    """Quiet stretches as the engine finds them: (first frame, enough speech before it?, each score inside it)."""
    talk = np.concatenate([speaking > 0, [True]])
    edges = [0, *(np.flatnonzero(np.diff(talk)) + 1)]
    runs, ready = [], False
    for i, j in zip(edges, edges[1:]):
        if talk[i]: ready = j - i >= ONSET
        else: runs.append((i, ready, *(s[i:j] for s in scores)))
    return runs


def replies(runs, lane, threshold, wait):
    """Reply times in ms. web/src/engine/policy.js is the same rule one frame at a time; tests/test_policy.py compares them."""
    out, armed = [], False
    for i, ready, *scores in runs:
        armed |= ready
        s = scores[lane][:LIMIT // STEP]
        go = np.flatnonzero(s[wait // STEP - 1:] > threshold) + wait // STEP
        if armed and (len(go) or len(s) == LIMIT // STEP):
            out.append((i + int(go[0] if len(go) else LIMIT // STEP)) * STEP)
            armed = False
    return out


def full(results):
    s, f, o = (replay.summary([r for r in results if g(r)]) for g in (lambda r: 1, lambda r: r.flagged, lambda r: not r.flagged))
    p95 = s["p95_ms"] if s["p95_ms"] != ">1000" else 9999
    return dict(all=s["cuts"] / s["holds"], flagged=f["cuts"] / f["holds"], ordinary=o["cuts"] / o["holds"], interrupted=s["interrupted"],
                misses=s["misses"], mean=s["mean_ms"], fmean=f["mean_ms"], p95=p95)


if __name__ == "__main__":
    lh.DATA, lh.AUDIO, trunk, question, words, out = sys.argv[1:]
    torch.set_num_threads(1)
    WORDS, FE = Words(words), LogMel()
    NET, ARM = shipped(trunk, question, WORDS)
    answers, _ = replay.load(lh.DATA, split.DEV)
    with Pool(4) as p: heard = p.map(hear, answers, chunksize=8)
    cut = [np.quantile(np.concatenate([r[2 + lane][9:] for h in heard for r in h]), np.arange(1, SCORES + 1) / (SCORES + 1)) for lane in (0, 1)]
    at = lambda a, runs, *policy: [a.origin + t for t in replies(runs, *policy)]
    def run(lane, t, w, fw=None):
        return replay.score(answers, [at(a, h, lane, t, fw if fw and a.flagged else w) for a, h in zip(answers, heard)])
    scores = cache(lambda *p: full(run(*p)))
    timers = {w: full(replay.score(answers, [at(a, h, 0, -np.inf, w) for a, h in zip(answers, heard)])) for w in WAIT}
    ok = lambda r: r["mean"] <= 300 and r["p95"] <= 1000
    fit = {w: r for w, r in timers.items() if ok(r)}
    tw = min(fit or timers, key=lambda w: (timers[w]["all"], timers[w]["mean"])); t = timers[tw]
    show = lambda n, p, r: print(f"{n:22}{p:26}" + "".join(f"{r[k]:9.1%}" for k in ("all", "flagged", "ordinary")) + f"{r['interrupted']:6}{r['misses']:6}{r['mean']:8.0f}{r['fmean']:8.0f}{r['p95']:6}")
    print(f"{'policy':48}{'all':>9}{'flagged':>9}{'ordinary':>9}{'int':>6}{'miss':>6}{'mean':>8}{'flagms':>8}{'p95':>6}")
    show("One timer", f"{tw} ms", t)
    keep = lambda r: (r["mean"] <= max(300, t["mean"]) and r["fmean"] <= 600 and r["p95"] <= 1000 and r["interrupted"] <= t["interrupted"] and r["all"] <= t["all"] + .01 and r["ordinary"] <= t["ordinary"] + .01 and r["misses"] <= t["misses"])
    chosen = {}
    for name, lane, grid in ("sound", 0, [(q, w, None) for q in range(SCORES) for w in WAIT]), ("sound + rule", 0, [(q, w, f) for q in range(SCORES) for w in WAIT for f in FLAGGED_WAIT[::2] if f > w]), ("question", 1, [(q, w, None) for q in range(SCORES) for w in WAIT]):
        got = [(r["flagged"], r["all"], r["mean"], p, r) for p in grid if keep(r := full(run(lane, cut[lane][p[0]], *p[1:])))]
        if not got: print(name, "has no setting within the limits"); continue
        *_, p, r = min(got, key=lambda g: g[:4])
        show(name, f"score>{cut[lane][p[0]]:.2f} wait {p[1]} {p[2] or ''}", r)
        chosen[name] = dict(score=lane + 1, threshold=round(float(cut[lane][p[0]]), 4), wait=p[1]), run(lane, cut[lane][p[0]], *p[1:])
    if {"sound", "question"} <= chosen.keys():
        for ref in "sound", "sound + rule":
            if ref in chosen:
                print("points saved by the question over", ref, {g: f"{x:.1f} ({a:.1f} to {b:.1f})" for g, (x, a, b, _) in replay.compare(chosen[ref][1], chosen["question"][1]).items()})
    steps = []
    for most in BUDGETS:                    # the page's slider: fewest pauses cut into when the mean wait may be this long
        step = {"most": most}
        for name, lane in ("sound", 0), ("question", 1):
            tried = [(r["all"], r["mean"], t, w) for t in cut[lane] for w in WAITS if (r := scores(lane, t, w))["mean"] <= most and r["p95"] <= 1000]
            if not tried: break
            c, mean, t, w = min(tried)
            step[name] = dict(score=lane + 1, threshold=round(float(t), 4), wait=w, cut=round(100 * c, 1), mean=round(mean))
        else: steps.append(step)
    for s in steps: print(s["most"], *(f"{n} {s[n]['cut']}% at {s[n]['mean']} ms (score>{s[n]['threshold']}, {s[n]['wait']})" for n in ("sound", "question")))
    Path(out).write_text(json.dumps(steps))
