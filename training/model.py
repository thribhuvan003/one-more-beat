"""One audio trunk, two answers: has the caller finished, judged from sound alone or from sound plus the question.

The trunk (convolutions, GRU blocks, heads) is adapted from CueLight (Apache-2.0, sshah03), cuelight/model.py at
1bec2a2, with only the GRU path kept, SiLU in place of GELU, and no upstream weights. The question branch is new.
"""
import torch, torch.nn.functional as F
from torch import nn
from features import DIM

D, BLOCKS, Q, EMB, TOKENS = 192, 2, 32, 64, 32


class Conv(nn.Module):
    """Depthwise-separable convolution over the current frame and the two before it."""
    def __init__(self, d_in):
        super().__init__()
        self.dw, self.pw = nn.Conv1d(d_in, d_in, 3, groups=d_in), nn.Conv1d(d_in, D, 1)

    def forward(self, x, past):
        x = torch.cat([past, x.transpose(1, 2)], -1)
        return F.silu(self.pw(self.dw(x))).transpose(1, 2), x[:, :, -2:]


class Block(nn.Module):
    def __init__(self):
        super().__init__()
        self.n1, self.n2, self.rnn = nn.LayerNorm(D), nn.LayerNorm(D), nn.GRU(D, D, batch_first=True)
        self.up, self.down = nn.Linear(D, 4 * D), nn.Linear(2 * D, D)

    def forward(self, x, h):
        y, h = self.rnn(self.n1(x), h[None])
        x = x + y
        a, g = self.up(self.n2(x)).chunk(2, -1)
        return x + self.down(a * F.silu(g)), h[0]


class Trunk(nn.Module):
    def __init__(self):
        super().__init__()
        self.register_buffer("mean", torch.zeros(DIM)); self.register_buffer("std", torch.ones(DIM))
        self.c1, self.c2 = Conv(DIM), Conv(D)
        self.blocks = nn.ModuleList(Block() for _ in range(BLOCKS))
        self.norm, self.head = nn.LayerNorm(D), nn.Linear(D, 2)

    def start(self, b=1):
        return [torch.zeros(b, DIM, 2), torch.zeros(b, D, 2), *(torch.zeros(b, D) for _ in range(BLOCKS))]

    def forward(self, x, state=None):
        """(B, T, 128) features -> logits (B, T, 2) [speaking, finished], hidden (B, T, D), next state.
        T = 1 with a carried state gives the same numbers as one long sequence."""
        c1, c2, *hs = state or self.start(len(x))
        x, c1 = self.c1((x - self.mean) / self.std, c1)
        x, c2 = self.c2(x, c2)
        new = [c1, c2]
        for block, h in zip(self.blocks, hs):
            x, h = block(x, h)
            new.append(h)
        h = self.norm(x)
        return self.head(h), h, new


class Question(nn.Module):
    """Bot line -> 32 numbers. Pretrained word vectors, then learned word pairs, then attention.
    Pairs and position keep "I updated your address. Anything else?" apart from "What is your address?"."""
    def __init__(self, vectors):
        super().__init__()
        self.emb = nn.Embedding.from_pretrained(vectors, freeze=True)
        self.pair, self.look = nn.Linear(2 * EMB, Q), nn.Linear(Q, 1)
        self.late = nn.Parameter(torch.zeros(1))

    def forward(self, ids):
        """ids (B, 32), right-aligned, 0 = empty. An empty line gives exactly zero."""
        e, on = self.emb(ids), (ids > 0).float()
        prev = F.pad(e[:, :-1], (0, 0, 1, 0))
        h = torch.tanh(self.pair(torch.cat([prev, e], -1)))
        w = self.look(h)[..., 0] + self.late * torch.arange(1 - TOKENS, 1) - 1e4 * (1 - on)
        return ((w.softmax(-1) * on)[..., None] * h).sum(1)


class Adapter(nn.Module):
    """Correction to the trunk's "finished" logit. Zero question vector, zero correction."""
    def __init__(self, interact=True):
        super().__init__()
        self.sound, self.prior, self.interact = nn.Linear(D, Q), nn.Linear(Q, 1, bias=False), interact
        nn.init.zeros_(self.prior.weight)

    def forward(self, h, q):
        d = self.prior(q)[..., 0]
        return d + (torch.tanh(self.sound(h)) * q).sum(-1) / Q ** .5 if self.interact else d
