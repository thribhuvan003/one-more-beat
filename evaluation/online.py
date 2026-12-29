"""The policy the page runs, with no reference boundaries: the model's own speech score decides when quiet starts.

web/src/engine/policy.js is the same loop. tests/policy.py checks that both give the same replies.
"""
STEP, LIMIT, ONSET = 20, 1000, 3


def replies(speaking, score, threshold, wait):
    """Reply times in ms from the first frame. Arms after three speech frames; a reply at 1000 ms of quiet is forced."""
    run = quiet = 0
    armed, out = False, []
    for i, (s, p) in enumerate(zip(speaking, score)):
        if s > 0:
            quiet, run = 0, run + 1
            armed |= run >= ONSET
            continue
        run, quiet = 0, quiet + STEP
        if armed and quiet >= wait and (p > threshold or quiet >= LIMIT):
            out.append((i + 1) * STEP)
            armed = False
    return out
