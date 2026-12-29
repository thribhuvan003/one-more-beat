"""The scored policy and the one on the page must reply at the same times."""
import json, subprocess, sys, tempfile, unittest
from pathlib import Path
import numpy as np
ROOT = Path(__file__).parent.parent
sys.path[:0] = [str(ROOT / "evaluation"), str(ROOT / "training")]
from page_policy import quiet_runs, replies


class Policy(unittest.TestCase):
    def test_same_replies(self):
        rng, cases, want = np.random.default_rng(0), [], []
        for _ in range(500):
            x = rng.normal(0, 1, (400, 3))
            x[:, 0] = np.convolve(x[:, 0], np.ones(rng.integers(1, 80)), "same")  # speech and quiet of many lengths
            lane, threshold, wait = int(rng.integers(2)), float(rng.normal(1.5, 1)), int(rng.integers(5, 30)) * 20
            cases.append(dict(lane=dict(score=lane + 1, threshold=threshold, wait=wait), logits=x.tolist()))
            want.append(replies(quiet_runs(*x.T), lane, threshold, wait))
        with tempfile.NamedTemporaryFile("w", suffix=".json") as f:
            json.dump(cases, f); f.flush()
            got = json.loads(subprocess.check_output(["node", ROOT / "tests/run_policy.mjs", f.name]))
        self.assertGreater(sum(map(len, want)), 500)
        self.assertEqual(got, want)


if __name__ == "__main__":
    unittest.main()
