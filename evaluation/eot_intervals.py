"""Error bars for the eot-bench result. Usage (with the harness's Python): eot_intervals.py FOLDER_WITH_ALL_RUNS

Each model keeps the setting that looked best for it at each limit; whole turns are then resampled 2,000 times.
Difference = first model minus second, so below zero favours the first.
"""
import json, sys
from pathlib import Path
import numpy as np, pandas as pd
from eot_harness.metrics import _fire_times_from_crossing, _first_crossing_times, _score_point_fire_times

ROOT = Path(sys.argv[1])
NAMES = {"question": "sound_and_question__*", "sound": "sound_only__*", "smart_turn": "smart_turn_audio_adapter__*"}


def outcome(run, limit):
    """Per hold span: cut into or not. Per finished turn: wait in seconds. Both with the turn's id."""
    t = pd.read_parquet(run / "metrics/tradeoff.parquet").query("policy_type == 'model'")
    best = t[t.mean_latency <= limit].sort_values(["cutoff_rate", "mean_latency"]).iloc[0]
    p = pd.read_parquet(run / "predictions.parquet")
    spans = p.groupby(["id", "span_index", "label"], as_index=False).silence_dur.max().rename(columns={"silence_dur": "span_dur"})
    spans = spans[(spans.label == "eot") | spans.span_dur.between(.2, 5)]
    if np.isnan(best.score_point_s): fire = _fire_times_from_crossing(spans, _first_crossing_times(p, threshold=best.threshold))
    else:
        at = p[np.isclose(p.silence_dur, best.score_point_s)][["id", "span_index", "p_eot"]]
        fire = np.where(spans.merge(at, on=["id", "span_index"], how="left").p_eot > best.threshold, 0, np.inf)
    act = np.minimum(np.maximum(fire, best.action_delay), best.timeout)
    spans = spans.assign(cut=(spans.span_dur > act + 1e-9).astype(float), wait=act)
    hold = spans[spans.label == "hold"].groupby("id").cut.agg(["sum", "count"])
    assert abs(hold["sum"].sum() / hold["count"].sum() - best.cutoff_rate) < 2e-3, "does not match the harness"
    return hold


rng, out = np.random.default_rng(0), {}
for limit in .3, .6:
    runs = {n: outcome(next(ROOT.glob(g)), limit) for n, g in NAMES.items()}
    ids = runs["sound"].index
    pick = rng.integers(0, len(ids), (2000, len(ids)))
    rate = {n: (h.loc[ids, "sum"].to_numpy()[pick].sum(1) / h.loc[ids, "count"].to_numpy()[pick].sum(1)) * 100 for n, h in runs.items()}
    for a, b in ("question", "smart_turn"), ("sound", "smart_turn"), ("question", "sound"):
        d = rate[a] - rate[b]
        out[f"{a} - {b}, {limit * 1000:.0f} ms"] = [round(float(v), 1) for v in (d.mean(), *np.percentile(d, (2.5, 97.5)))]
print(json.dumps(out, indent=1))
