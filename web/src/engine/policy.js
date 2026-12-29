// When would the bot reply? The same rule as evaluation/page_policy.py, one 20 ms frame at a time.
export const STEP = 20, LIMIT = 1000, ONSET = 3;

/** lane: { score: 1 | 2, threshold, wait }. Feed logits in order; true on the frame where the bot would reply. */
export function createLane({ score, threshold, wait }) {
  let run = 0, armed = false, quiet = 0;
  return (logits) => {
    if (logits[0] > 0) {
      quiet = 0;
      if (++run >= ONSET) armed = true;
      return false;
    }
    run = 0;
    quiet += STEP;
    if (!armed || quiet < wait || (logits[score] <= threshold && quiet < LIMIT)) return false;
    armed = false;
    return true;
  };
}
