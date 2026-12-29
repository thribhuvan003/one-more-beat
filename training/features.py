"""Causal log-mel front end. Adapted from CueLight (Apache-2.0, sshah03), cuelight/features.py at 1bec2a2.

Changes: the mel bank is built here from the HTK formula instead of being loaded with upstream weights, and the
power spectrum uses fixed cosine and sine matrices so Python and the exported graph run the same arithmetic.
"""
import math
import numpy as np, torch
import torch.nn.functional as F

SR, HOP, FRAME, WIN, N_FFT, MELS, EPS = 16000, 160, 320, 400, 512, 64, 1e-6
DIM, KEEP = 2 * MELS, WIN - HOP


def mel_bank():
    hz = lambda m: 700 * (10 ** (m / 2595) - 1)
    edges = hz(np.linspace(0, 2595 * math.log10(1 + 8000 / 700), MELS + 2))
    f = np.arange(N_FFT // 2 + 1) * SR / N_FFT
    up = (f[:, None] - edges[:-2]) / (edges[1:-1] - edges[:-2])
    down = (edges[2:] - f[:, None]) / (edges[2:] - edges[1:-1])
    return torch.tensor(np.maximum(0, np.minimum(up, down)), dtype=torch.float32)


class LogMel(torch.nn.Module):
    def __init__(self):
        super().__init__()
        n, k = np.arange(WIN), np.arange(N_FFT // 2 + 1)[:, None]
        w = 0.5 - 0.5 * np.cos(2 * np.pi * n / (WIN - 1))
        for name, m in ("cos", np.cos), ("sin", np.sin):
            self.register_buffer(name, torch.tensor((m(2 * np.pi * k * n / N_FFT) * w).T, dtype=torch.float32), False)
        self.register_buffer("fb", mel_bank(), False)

    def frames(self, x):
        w = x.unfold(-1, WIN, HOP)
        return self.mel(w)

    def mel(self, w):
        return torch.log(((w @ self.cos) ** 2 + (w @ self.sin) ** 2) @ self.fb + EPS)

    def forward(self, wav):
        """(B, 320 n) samples -> (B, n, 128). Frame i sees audio up to sample 320 (i + 1) and nothing later."""
        m = self.frames(F.pad(wav, (KEEP, 0)))
        return m.reshape(m.shape[0], -1, DIM)

    def step(self, chunk, state):
        """320 new samples and the previous 240 -> one feature frame and the next state."""
        x = torch.cat([state, chunk], -1)
        m = self.mel(torch.stack([x[:, :WIN], x[:, HOP:HOP + WIN]], 1))
        return m.reshape(-1, DIM), x[:, -KEEP:]
