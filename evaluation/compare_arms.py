"""Pick one policy per arm on development and compare. Usage: compare_arms.py DATA WORK

Same limits, grids and selection order as EVALUATION.md in the build pack. Labels are unaudited, so provisional.
T one timer, R question rule, A audio, AR audio + longer wait if flagged, B/D/P fitted rivals,
C Q's network told one fixed line, Q audio + question,
Q0 Q's policy with the question removed, QS Q's policy with some other question (mean of 10 shuffles).
"""
import sys
from itertools import product
from pathlib import Path
import numpy as np
import replay, split

MIN, FLAGGED_MIN = range(200, 301, 20), range(200, 601, 20)
SCORE = [round(.05 * i, 2) for i in range(1, 20)]   # share of the arm's own training scores left below the threshold
GRID = {"T": [(x,) for x in MIN], "R": [(a, b) for a in MIN for b in FLAGGED_MIN if b >= a],
        "AR": [(t, a, b) for t in SCORE for a in MIN for b in FLAGGED_MIN if b >= a],
        **{k: list(product(SCORE, MIN)) for k in "ABDPCQ"}}


class Fold:
    """Thresholds are quantiles of each arm's training scores, so a shifted logit does not cost an arm settings."""
    def __init__(s, data, work, name):
        s.cut = {k: np.quantile(v[v > -99], SCORE) for k, v in np.load(work / "arms-train.npz").items()}
        s.answers, _ = replay.load(data, getattr(split, name.upper()))
        rows = [(i, a.flagged, r - b, k == len(a.pauses)) for i, a in enumerate(s.answers)
                for k, (b, r) in enumerate(a.pauses + [(a.end, 10 ** 12)])]
        s.turn, s.flag, s.gap, s.end = map(np.array, zip(*rows))
        s.arms, s.memo = dict(np.load(work / f"arms-{name}.npz")), {}
        s.arms["Q0"] = s.arms["A"]

    def fire(s, arm, score, wait):
        """First 20 ms step at or after `wait` whose score passes, else 1000 ms."""
        if (arm, score, wait) not in s.memo:
            of = "A" if arm == "A" else "Q" if arm[0] == "Q" else arm
            hit = s.arms[arm] > s.cut[of][SCORE.index(score)]
            hit[:, :(wait - 200) // 20] = False
            s.memo[arm, score, wait] = np.where(hit.any(1), 200 + 20 * hit.argmax(1), 1000)
        return s.memo[arm, score, wait]

    def wait(s, arm, p):
        if arm in ("T", "R"): return np.where(s.flag, p[-1], p[0])
        if arm == "AR": return np.where(s.flag, s.fire("A", p[0], p[2]), s.fire("A", p[0], p[1]))
        return s.fire(arm, *p)

    def stats(s, w):
        h, f, cut = ~s.end, s.flag, (s.gap > w) & ~s.end
        e = np.sort(w[s.end])
        return dict(all=cut.sum() / h.sum(), flagged=cut[f].sum() / (h & f).sum(), ordinary=cut[~f].sum() / (h & ~f).sum(),
                    interrupted=len(set(s.turn[cut])), mean=e.mean(), fmean=w[s.end & f].mean(), p95=e[int(np.ceil(.95 * len(e))) - 1])

    def results(s, w):
        it = iter(w)
        return replay.score(s.answers, [[b + d for (b, r), d in ((x, int(next(it))) for x in a.pauses + [(a.end, 10 ** 12)])
                                         if b + d < r] for a in s.answers])


def allowed(r, t, ref=None):
    ok = (r["mean"] <= 300 and r["fmean"] <= 600 and r["p95"] <= 1000 and r["interrupted"] <= t["interrupted"]
          and r["all"] <= t["all"] + .01 and r["ordinary"] <= t["ordinary"] + .01)
    return ok and (ref is None or (allowed(r, ref) and r["mean"] <= ref["mean"] + 20 and r["fmean"] <= ref["fmean"] + 20))


def pick(fold, arm, t, ref=None):
    ok = [(r["flagged"], r["all"], r["mean"], p) for p in GRID[arm] if allowed(r := fold.stats(fold.wait(arm, p)), t, ref)]
    return (min(ok) if ok else None), len(ok)


def auc(f, arm, keep):
    a, b = (f.arms[arm][m & keep, 0] for m in (f.end, ~f.end))
    return (a[:, None] > b).mean() + .5 * (a[:, None] == b).mean()


if __name__ == "__main__":
    train, dev = (Fold(sys.argv[1], Path(sys.argv[2]), n) for n in ("train", "dev"))
    print("LABELS ARE NOT AUDITED\n\nEnds ranked above pauses at 200 ms of quiet (0.5 is a coin flip): development all, flagged, ordinary; training")
    for arm in "ABDPCQ": print(f"  {arm}", *(f"{auc(*x):.3f}" for x in ((dev, arm, dev.flag | True), (dev, arm, dev.flag), (dev, arm, ~dev.flag), (train, arm, train.flag | True))))
    print("  QS", f"{np.mean([auc(dev, f'QS{i}', dev.flag | True) for i in range(10)]):.3f}")
    t, tt = (f.stats(np.full(len(f.gap), 300)) for f in (dev, train))
    print(f"\n{'arm':4}{'policy':20}{'all':>8}{'flagged':>9}{'ordinary':>9}{'interrupted':>12}{'mean ms':>9}{'flagged ms':>11}{'p95':>6}  settings passing, also passes on training")
    show = lambda n, p, r, tail: print(f"{n:4}{str(p):20}{r['all']:8.1%}{r['flagged']:9.1%}{r['ordinary']:9.1%}{r['interrupted']:12}{r['mean']:9.1f}{r['fmean']:11.1f}{r['p95']:6.0f}  {tail}")
    found = {}
    for arm in ("T", "R", "A", "AR", "B", "D", "P", "C"):
        best, n = pick(dev, arm, t)
        if best is None: print(f"{arm:4}no setting meets the limits (0 of {len(GRID[arm])})"); continue
        found[arm] = best[3]
        show(arm, best[3], dev.stats(dev.wait(arm, best[3])), f"{n} of {len(GRID[arm])}, {allowed(train.stats(train.wait(arm, best[3])), tt)}")
    ref = min(found, key=lambda a: [dev.stats(dev.wait(a, found[a]))[k] for k in ("flagged", "all", "mean")])
    print("reference:", ref)
    r = dev.stats(dev.wait(ref, found[ref]))
    best, n = pick(dev, "Q", t, r)
    if best is None:
        best, _ = pick(dev, "Q", t); print("Q has no setting that also meets the limits against the reference", "" if best else "or the timer")
    if best:
        p = best[3]
        show("Q", p, dev.stats(dev.wait("Q", p)), f"{n} of {len(GRID['Q'])}, {allowed(train.stats(train.wait('Q', p)), tt)}")
        show("Q0", p, dev.stats(dev.fire("Q0", *p)), "")
        s = [dev.stats(dev.fire(f"QS{i}", *p)) for i in range(10)]
        show("QS", p, {k: np.mean([x[k] for x in s]) for k in s[0]} | {"interrupted": round(np.mean([x["interrupted"] for x in s]))}, "")
        b = dev.results(dev.wait("Q", p))
        for ref in "T", "A", "C", "P":
            a = dev.results(dev.wait(ref, found[ref]))
            for key in "caller", "agent":
                print(f"points saved by Q over {ref}, 95% by {key}:", {g: f"{x:.1f} ({lo:.1f} to {hi:.1f})" for g, (x, lo, hi, _) in replay.compare(a, b, key).items()})
