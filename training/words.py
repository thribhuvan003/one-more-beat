"""Bot line -> word-piece ids, and the small vector table those ids point at.

The vectors are potion-base-2M (MIT, MinishLab), cut to common English pieces and stored as int8. web/src/engine/words.js does
the same split; tests/ compares the two.
"""
import json, re
from pathlib import Path
import numpy as np, torch

KEEP, TOKENS = 12000, 32


def build(folder, out):
    """Write words.json (pieces) and words.bin (int8 rows). Row 0 is the empty slot and stays zero."""
    from safetensors.numpy import load_file
    vec = load_file(Path(folder) / "model.safetensors")["embeddings"]
    vocab = json.loads((Path(folder) / "tokenizer.json").read_text())["model"]["vocab"]
    pieces = [w for w, _ in sorted(vocab.items(), key=lambda t: t[1]) if re.fullmatch("(##)?[a-z]+", w)][:KEEP]
    rows = np.stack([vec[vocab[w]] for w in pieces])
    scale = 127 / np.abs(rows).max()
    table = np.concatenate([np.zeros((1, rows.shape[1])), np.round(rows * scale)]).astype(np.int8)
    (Path(out) / "words.json").write_text(json.dumps(pieces, separators=(",", ":")))
    (Path(out) / "words.bin").write_bytes(table.tobytes())


class Words:
    def __init__(self, folder):
        pieces = json.loads((Path(folder) / "words.json").read_text())
        self.id = {w: i + 1 for i, w in enumerate(pieces)}
        table = np.frombuffer((Path(folder) / "words.bin").read_bytes(), np.int8).reshape(len(pieces) + 1, -1)
        self.table = torch.tensor(table / 32, dtype=torch.float32)

    def __call__(self, text):
        """Last 32 pieces, right-aligned. Longest match first; a word with an unknown part is skipped."""
        ids = []
        for word in re.findall("[a-z]+", text.lower()):
            found, a = [], 0
            while a < len(word):
                b = next((b for b in range(len(word), a, -1) if ("##" if a else "") + word[a:b] in self.id), None)
                if b is None: found = []; break
                found.append(self.id[("##" if a else "") + word[a:b]]); a = b
            ids += found
        ids = ids[-TOKENS:]
        return [0] * (TOKENS - len(ids)) + ids


if __name__ == "__main__":
    import sys
    build(*sys.argv[1:3])
