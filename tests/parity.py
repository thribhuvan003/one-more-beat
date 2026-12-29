"""The browser engine must agree with PyTorch within 1e-4 in probability. Usage: parity.py WEIGHTS_DIR

Compares the whole sequence in Python, 20 ms steps in Python, and the shipped WASM file run by Node.
"""
import json, subprocess, sys, tempfile
from pathlib import Path
import numpy as np, torch
ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(ROOT / "training"))
from export import pack, shipped
from features import FRAME, LogMel
from words import Words

torch.set_num_threads(1)
weights = Path(sys.argv[1])
words = Words(weights)
net, arm = shipped(weights / "trunk.pt", weights / "question.pt", words)
rng, n = np.random.default_rng(0), 500
t = np.arange(n * FRAME) / 16000
audio = {"silence": 0 * t, "noise": rng.normal(0, .1, len(t)), "impulse": (np.arange(len(t)) % 7001 == 0) * .9,
         "tones": .4 * np.sin(2 * np.pi * (200 + 40 * np.sin(5 * t)) * t) * (np.sin(3 * t) > 0) + rng.normal(0, 1e-3, len(t))}
lines = ["What is your phone number?", "", "I updated your address. Anything else?", "zxqj ünknown 42"]
fe, worst = LogMel(), {}
with torch.no_grad(), tempfile.TemporaryDirectory() as tmp:
    Path(tmp, "model.bin").write_bytes(pack(net, arm))
    for (name, x), line in zip(audio.items(), lines):
        x = torch.tensor(x, dtype=torch.float32)[None]
        ids = torch.tensor([words(line)])
        full, h, _ = net(fe(x))
        q = arm.ask(ids)
        both = full[0, :, 1] + arm.fix(h[0], q.expand(n, -1))
        whole = torch.sigmoid(torch.cat([full[0], both[:, None]], 1)).numpy()
        if not ids.any(): assert torch.equal(both, full[0, :, 1]), "no question must equal audio only"
        past, state, steps = torch.zeros(1, 240), net.start(), []
        for i in range(n):
            f, past = fe.step(x[:, i * FRAME:(i + 1) * FRAME], past)
            o, _, state = net(f[:, None], state)
            steps.append(o[0, 0])
        steps = torch.sigmoid(torch.stack(steps)).numpy()
        x.numpy().tofile(Path(tmp, "x.f32")); Path(tmp, "line.json").write_text(json.dumps({"line": line, "ids": ids[0].tolist()}))
        run = subprocess.run(["node", ROOT / "tests/run_wasm.mjs", tmp], capture_output=True, text=True)
        assert run.returncode == 0, run.stderr
        wasm = 1 / (1 + np.exp(-np.fromfile(Path(tmp, "out.f32"), "<f4").reshape(-1, 3)))
        worst[name] = np.abs(steps - whole[:, :2]).max(), np.abs(wasm - whole).max()
        assert max(worst[name]) <= 1e-4 and ((wasm > .5) == (whole > .5)).all(), (name, worst[name])
        print(f"{name:8} steps vs sequence {worst[name][0]:.1e}   WASM vs Python {worst[name][1]:.1e}   {run.stdout.strip()}")
