"""Offline checks for evaluation/eot_adapter.py with made-up audio. Needs the same BEAT_ variables."""
import sys, unittest
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path(__file__).parent.parent / "evaluation"))
from eot_adapter import SoundAndQuestion, SoundOnly

X = np.random.default_rng(0).normal(0, .05, 32000).astype(np.float32)
item = lambda n, *said, x=X: {"audio": {"array": x[:n], "sampling_rate": 16000}, "messages": [{"role": r, "content": c} for r, c in said]}
ASK = ("assistant", "What is your phone number?")


class Adapter(unittest.TestCase):
    def test_empty_batch(self):
        self.assertEqual(SoundOnly().predict_batch([]), [])

    def test_order_and_carried_state_do_not_matter(self):
        batch = [item(n, ASK) for n in (3200, 9600, 16000, 31000)]
        forward = SoundAndQuestion().predict_batch(batch)
        self.assertTrue(np.allclose(forward, SoundAndQuestion().predict_batch(batch[::-1])[::-1], atol=1e-5))

    def test_later_audio_changes_nothing(self):
        y = X.copy(); y[16000:] = .5
        self.assertEqual(SoundOnly().predict_batch([item(16000)]), SoundOnly().predict_batch([item(16000, x=y)]))

    def test_caller_words_are_ignored(self):
        a, b = SoundAndQuestion().predict_batch([item(16000, ASK), item(16000, ASK, ("user", "five five five"))])
        self.assertAlmostEqual(a, b, 6)

    def test_no_question_is_sound_only(self):
        for said in [(), (("user", "hi"),), (("assistant", ""),)]:
            self.assertEqual(SoundAndQuestion().predict_batch([item(16000, *said)]), SoundOnly().predict_batch([item(16000)]))


if __name__ == "__main__":
    unittest.main()
