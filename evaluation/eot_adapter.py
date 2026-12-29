"""One More Beat for LiveKit's eot-bench harness, running the shipped int8 weights.

Set BEAT_TRUNK, BEAT_QUESTION and BEAT_WORDS to the trained files. Reads caller audio and the bot's last line only.
Every score comes from the audio up to that moment. A turn's prefixes are cut from one recording, so the state is
carried on when a new prefix starts with exactly the samples already heard, and rebuilt from zero otherwise.
"""
import os, sys
from pathlib import Path
import numpy as np, torch
sys.path.insert(0, str(Path(__file__).parent.parent / "training"))
from export import shipped
from features import FRAME, KEEP, LogMel
from words import Words

torch.set_num_threads(1)


def last_bot_line(messages):
    return next((str(m.get("content") or "") for m in reversed(messages or []) if m.get("role") == "assistant"), "")


class SoundOnly:
    display_name = "One More Beat (sound only)"
    adapter_id = "one-more-beat-sound"

    def __init__(self):
        self.words = Words(os.environ["BEAT_WORDS"])
        self.net, self.arm = shipped(os.environ["BEAT_TRUNK"], os.environ["BEAT_QUESTION"], self.words)
        self.fe = LogMel()
        self.heard = None

    def supports_language(self, code):
        return code.split("-")[0].lower() == "en"

    @torch.no_grad()
    def hear(self, x):
        """Hidden vector and "finished" logit after the last whole frame of x."""
        n = len(x) // FRAME * FRAME
        same = self.heard is not None and 0 < len(self.heard) <= n and np.array_equal(self.heard, x[:len(self.heard)])
        if not same: self.heard, self.past, self.state, self.last = x[:0], torch.zeros(1, KEEP), self.net.start(), (torch.zeros(1, self.net.norm.normalized_shape[0]), torch.zeros(1))
        new = torch.from_numpy(x[len(self.heard):n].astype(np.float32))[None]
        if new.shape[1]:
            m = self.fe.frames(torch.cat([self.past, new], 1)).reshape(1, new.shape[1] // FRAME, -1)
            self.past = torch.cat([self.past, new], 1)[:, -KEEP:]
            out, h, self.state = self.net(m, self.state)
            self.last = h[0, -1:], out[0, -1:, 1]
        self.heard = x[:n].copy()
        return self.last

    def score(self, h, z, item):
        return z

    def predict_batch(self, batch):
        out = []
        for item in batch:
            assert int(item["audio"]["sampling_rate"]) == 16000
            z = self.score(*self.hear(np.asarray(item["audio"]["array"], np.float32)), item)
            out.append(float(torch.sigmoid(z)))
        return out


class SoundAndQuestion(SoundOnly):
    display_name = "One More Beat"
    adapter_id = "one-more-beat"

    @torch.no_grad()
    def score(self, h, z, item):
        ids = torch.tensor([self.words(last_bot_line(item.get("messages")))])
        return z + self.arm.fix(h, self.arm.ask(ids))
