"""Replay waiting policies over annotated pauses. Usage: python3 replay.py DATA_DIR

A policy is wait(question, elapsed_ms) -> ms of quiet before replying. It is asked at the start of every quiet
stretch and never sees the length of the pause, the caller's words or whether the answer is over.
"""

import csv, json, math, re, subprocess, sys
from collections import Counter, namedtuple
from itertools import groupby
from pathlib import Path
from random import Random
import split

HORIZON = 1000  # ms after the true end before a silent policy counts as a miss
Answer = namedtuple("Answer", "sid caller agent question flagged origin pauses end censored")
Result = namedtuple("Result", "caller agent flagged holds cuts interrupted first_reply delay censored")

FIELD = re.compile(r"\b(number|digits?|pin|zip|postcode|code|date|birthday|dob|month|day|year|e ?mail|address|street)\b")
ASK = re.compile(r"\b(what|which|when|where|can|could|may|would|tell|give|provide|read|confirm|verify|spell|need|say|repeat)\b")


def is_flagged(question):
    q = " ".join(re.findall("[a-z]+", question.lower()))
    return bool(FIELD.search(q) and ASK.search(q))


def word_spans(segments):
    """Absolute word times, or None if the machine timing is malformed."""
    spans = []
    for s in segments:
        t, off, dur = s["offset_ms"], s.get("word_offsets_ms"), s.get("word_durations_ms")
        if not off or not dur or len(off) != len(dur): return None
        if any(o < 0 or d <= 0 or o + d > s["duration_ms"] for o, d in zip(off, dur)): return None
        spans += [(t + o, t + o + d) for o, d in zip(off, dur)]
    return sorted(spans)


def parse(sid, caller, agent, segments):
    """Day 1 labeler: word gaps of 200-5000 ms are pauses, the last word is the end. Returns answers, drop counts."""
    text = lambda s: re.sub(r"\[[^]]*\]", "", s["human_transcript"] or "").strip()
    stop = lambda s: s["offset_ms"] + s["duration_ms"]
    segs = sorted((s for s in segments if text(s)), key=lambda s: s["offset_ms"])
    runs = [list(g) for _, g in groupby(segs, lambda s: s["speaker_role"])]
    answers, drops = [], Counter()
    for i, c in enumerate(runs):
        if c[0]["speaker_role"] != "caller": continue
        if i == 0: drops["no question before"] += 1; continue
        if i == len(runs) - 1: drops["no reply after"] += 1; continue
        a, b = runs[i - 1], runs[i + 1]
        origin = max(map(stop, a))
        if origin > c[0]["offset_ms"] or max(map(stop, c)) > b[0]["offset_ms"]: drops["overlap"] += 1; continue
        spans = word_spans(c)
        if spans is None: drops["bad word timing"] += 1; continue
        pauses, right = [], spans[0][1]
        for l, r in spans[1:]:
            if l - right >= 200: pauses.append((right, l))
            right = max(right, r)
        if any(l - r > 5000 for r, l in pauses): drops["pause over 5 s"] += 1; continue
        # Quiet after the end is observed until the caller speaks again, or the last annotation in the call.
        heard = runs[i + 2][0]["offset_ms"] if i + 2 < len(runs) else max(map(stop, segs))
        q = text(a[-1])
        answers.append(Answer(sid, caller, agent, q, is_flagged(q), origin, pauses, right, heard - right < HORIZON))
    return answers, dict(drops)


def load(data, fold):
    """Answers and drop counts for train or development. Anything else is refused."""
    if fold not in (split.TRAIN, split.DEV): raise PermissionError("only train and development may be read")
    rev = subprocess.check_output(["git", "-C", data, "rev-parse", "HEAD"], text=True).strip()
    if rev != split.REV: raise ValueError("data is not at the pinned revision")
    answers, drops = [], Counter()
    for sid, k in split.read_locked().items():
        if k != fold: continue
        m = json.loads(Path(data, "data/metadata", sid + ".json").read_text())
        segs = json.loads(Path(data, "data/transcript", sid + ".json").read_text())
        a, d = parse(sid, m["caller"]["speaker_id"], m["agent"]["speaker_id"], segs)
        answers += a; drops.update(d)
    return answers, dict(drops)


def replay(answers, wait):
    """Reply times per answer. The caller wins ties; replying never stops later pauses from being tested."""
    events = []
    for a in answers:
        times = []
        for start, resume in a.pauses + [(a.end, math.inf)]:
            t = start + wait(a.question, start - a.origin)
            if t < resume: times.append(t)
        events.append(times)
    return events


def score(answers, events):
    """Compare reply times from any source with the reference pauses and ends."""
    out = []
    for a, times in zip(answers, events, strict=True):
        cuts = sum(any(s <= t < r for t in times) for s, r in a.pauses)
        delay = min((t - a.end for t in times if a.end <= t <= a.end + HORIZON), default=None)
        out.append(Result(a.caller, a.agent, a.flagged, len(a.pauses), cuts, any(t < a.end for t in times),
                          min(times, default=None), delay, a.censored))
    return out


def p95(delays):
    v = sorted(math.inf if d is None else d for d in delays)
    if not v: return None
    x = v[math.ceil(.95 * len(v)) - 1]
    return ">1000" if x == math.inf else x


def summary(results):
    d = [r.delay for r in results]
    return dict(holds=sum(r.holds for r in results), cuts=sum(r.cuts for r in results), ends=len(d),
                interrupted=sum(r.interrupted for r in results), misses=d.count(None),
                mean_ms=round(sum(HORIZON if x is None else x for x in d) / len(d), 3) if d else None,
                p95_ms=p95([r.delay for r in results if not r.censored]),
                p95_worst=p95([None if r.censored else r.delay for r in results]),
                censored=sum(r.censored for r in results))


def tally(ref, new, key):
    """Per cluster: [saved, holds] for all, flagged and ordinary pauses."""
    by = {}
    for a, b in zip(ref, new, strict=True):
        t = by.setdefault(getattr(a, key), [0] * 6)
        for j in (0, 2 if a.flagged else 4):
            t[j] += a.cuts - b.cuts
            t[j + 1] += a.holds
    return by


def compare(ref, new, key="caller", draws=10000):
    """Points of cut pauses saved versus ref: {group: (saving, low, high, undefined draws)}."""
    by = list(tally(ref, new, key).values())
    points = lambda t, j: 100 * t[j] / t[j + 1] if t[j + 1] else None
    rng, total = Random(2393), list(map(sum, zip(*by)))
    sums = [list(map(sum, zip(*rng.choices(by, k=len(by))))) for _ in range(draws)]
    out = {}
    for j, name in (0, "all"), (2, "flagged"), (4, "ordinary"):
        v = sorted(x for t in sums if (x := points(t, j)) is not None)
        low, high = (v[int(.025 * len(v))], v[int(.975 * len(v)) - 1]) if v else (None, None)
        out[name] = points(total, j), low, high, draws - len(v)
    return out


def timer(ordinary, flagged):
    return lambda question, elapsed: flagged if is_flagged(question) else ordinary


def fit(train, vary):
    """Day 1 grid: fewest cuts on train within a 300 ms mean wait."""
    best = []
    for lo in range(200, 301, 20):
        for hi in range(lo, 601, 20) if vary else [lo]:
            res = score(train, replay(train, timer(lo, hi)))
            s = summary(res)
            if s["mean_ms"] <= 300:
                best.append((s["cuts"], sum(r.cuts for r in res if r.flagged), s["mean_ms"], hi, lo))
    *_, hi, lo = min(best)
    return lo, hi


def groups(results):
    return [("all", results), ("flagged", [r for r in results if r.flagged]),
            ("ordinary", [r for r in results if not r.flagged])]


def report(name, results):
    for group, rs in groups(results):
        s = summary(rs)
        print(f"{name:15}{group:9}{s['cuts']:4}/{s['holds']:<4}{100 * s['cuts'] / s['holds']:6.1f}%"
              f"{s['interrupted']:6}/{s['ends']:<4}{s['mean_ms']:9.1f}{s['p95_ms']:>6}{s['p95_worst']:>7}"
              f"{s['misses']:7}{s['censored']:9}")


def main(data):
    (train, drop0), (dev, drop1) = load(data, split.TRAIN), load(data, split.DEV)
    print("LABELS ARE NOT AUDITED: pauses are gaps in machine word timing.\n")
    for name, a, d in ("train", train, drop0), ("development", dev, drop1):
        holds = [x for x in a if x.pauses]
        print(f"{name}: {len(a)} answers, {sum(len(x.pauses) for x in a)} pauses, "
              f"{len({x.caller for x in a})} callers, {len({x.caller for x in holds if x.flagged})} with flagged pauses")
        print("  dropped answers:", d)
    (lo, _), rule = fit(train, False), fit(train, True)
    arms = {f"timer {lo}": timer(lo, lo), f"rule {rule[0]}/{rule[1]}": timer(*rule)}
    print("\nFitted on train, shown on development\n")
    print(f"{'policy':15}{'group':9}{'pauses cut':>16}{'cut answers':>13}{'mean ms':>8}{'p95':>6}{'worst':>7}{'misses':>7}{'censored':>9}")
    res = {n: score(dev, replay(dev, p)) for n, p in arms.items()}
    for n, r in res.items(): report(n, r)
    ref, new = res.values()
    for key in "caller", "agent":
        print(f"\nCut pauses saved by the rule, points (95% interval, 10,000 draws by {key})")
        for g, (x, a, b, u) in compare(ref, new, key).items():
            print(f"  {g:9}{x:6.1f}  ({a:.1f} to {b:.1f}), undefined draws {u}")
    by = tally(ref, new, "caller")
    print("\nPer caller: pauses saved / pauses, and points saved with that caller left out")
    print(f"  {'caller':8}{'all':>9}{'flagged':>9}{'ordinary':>10}{'all left out':>14}{'flagged left out':>18}")
    for c, t in sorted(by.items()):
        rest = [sum(x) for x in zip(*(v for k, v in by.items() if k != c))]
        cells = [f"{t[j]}/{t[j + 1]}" for j in (0, 2, 4)]
        print(f"  {c:<8}{cells[0]:>9}{cells[1]:>9}{cells[2]:>10}{100 * rest[0] / rest[1]:14.1f}{100 * rest[2] / rest[3]:18.1f}")


def write_pauses(data, out):
    """One private row per pause or end. No text."""
    with open(out, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow("sid fold answer pause caller agent label start_ms stop_ms flagged censored audited".split())
        for fold in split.TRAIN, split.DEV:
            last = None
            for a in load(data, fold)[0]:
                n, last = (n + 1 if a.sid == last else 0), a.sid
                for i, (s, r) in enumerate(a.pauses + [(a.end, "")]):
                    w.writerow([a.sid, fold, n, i, a.caller, a.agent, "END" if r == "" else "HOLD", s, r,
                                int(a.flagged), int(a.censored), 0])


if __name__ == "__main__":
    main(sys.argv[1])
    write_pauses(sys.argv[1], split.HERE / "pauses.csv")
