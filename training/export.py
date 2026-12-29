"""Pack the trained weights for the browser. Usage: export.py TRUNK.pt QUESTION.pt WORDS_DIR WEB_MODEL_DIR

Matrices become int8 with one scale per output row; the rest stays float32. `rounded` applies the same rounding to a
PyTorch model, so every score we report comes from the weights that ship. Also writes bench/audio.onnx for the speed comparison.
"""
import json, shutil, sys
from pathlib import Path
import numpy as np, torch
from features import KEEP, FRAME, LogMel
from fit_question import Arm
from model import BLOCKS, D, Q, Trunk
from words import Words


def small(w):
    """Weight matrix (outs, ins) -> int8 values and one scale per row."""
    s = (w.abs().amax(1, keepdim=True) / 127).clamp(min=1e-12)
    return torch.round(w / s).to(torch.int8), s


def matrices(net):
    return [p for n, p in net.named_parameters() if p.requires_grad and p.dim() >= 2 and ".dw." not in n and p.shape[-1] > 1 or ".pw.weight" in n]


@torch.no_grad()
def rounded(net):
    for p in matrices(net):
        w = p[..., 0] if p.dim() == 3 else p
        v, s = small(w)
        w.copy_(v * s)
    return net


@torch.no_grad()
def pack(net, arm):
    out = []
    floats = lambda *ts: out.extend(t.numpy().astype("<f4").tobytes() for t in ts)
    def linear(w, b):
        v, s = small(w[..., 0] if w.dim() == 3 else w)
        floats(s[:, 0]); out.append(v.T.contiguous().numpy().tobytes()); floats(b)
    layer = lambda m: linear(m.weight, m.bias)
    norm = lambda m: floats(m.weight, m.bias)
    table = arm.ask.emb.weight
    floats(torch.tensor([D, BLOCKS, Q, len(table)], dtype=torch.float32), net.mean, net.std)
    for c in net.c1, net.c2:
        floats(*c.dw.weight[:, 0].T.contiguous(), c.dw.bias); layer(c.pw)
    for b in net.blocks:
        norm(b.n1); norm(b.n2)
        linear(b.rnn.weight_ih_l0, b.rnn.bias_ih_l0); linear(b.rnn.weight_hh_l0, b.rnn.bias_hh_l0)
        layer(b.up); layer(b.down)
    norm(net.norm); layer(net.head); layer(arm.ask.pair); layer(arm.ask.look); floats(arm.ask.late)
    layer(arm.fix.sound); floats(arm.fix.prior.weight[0])
    out.append((table * 32).round().to(torch.int8).numpy().tobytes())
    return b"".join(out)


class Step(torch.nn.Module):
    """One 20 ms step as a plain graph, for ONNX Runtime."""
    def __init__(self, net):
        super().__init__(); self.fe, self.net = LogMel(), net

    def forward(self, chunk, past, c1, c2, *hs):
        x, past = self.fe.step(chunk, past)
        out, _, new = self.net(x[:, None], [c1, c2, *hs])
        return (out[:, 0], past, *new)


def onnx(net, path):
    names = ["past", "c1", "c2", *(f"h{i}" for i in range(BLOCKS))]
    torch.onnx.export(Step(net), (torch.zeros(1, FRAME), torch.zeros(1, KEEP), *net.start()), path, dynamo=False,
                      input_names=["chunk", *names], output_names=["out", *(n + "_next" for n in names)], opset_version=17)


def shipped(trunk, question, words):
    net, arm = Trunk().eval(), Arm("Q", words).eval()
    net.load_state_dict(torch.load(trunk)); arm.load_state_dict(torch.load(question))
    return rounded(net), rounded(arm)


if __name__ == "__main__":
    trunk, question, folder, web = sys.argv[1:]
    net, arm = shipped(trunk, question, Words(folder))
    blob = pack(net, arm)
    (Path(web) / "model.bin").write_bytes(blob)
    shutil.copy(Path(folder) / "words.json", web)
    onnx(net, Path(__file__).parent.parent / "bench/audio.onnx")
    print("model.bin", len(blob), "bytes")
