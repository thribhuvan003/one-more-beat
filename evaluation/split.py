"""Fetch the pinned calls and lock the split. Usage: python3 split.py DATA_DIR

Puts metadata plus train and development transcripts on disk. Test and discarded transcripts stay out.
"""
import csv, hashlib, json, subprocess, sys
from collections import Counter, defaultdict
from pathlib import Path

URL = "https://github.com/cricketclub/gridspace-stanford-harper-valley.git"
REV = "0bd721e877c4a85d8c13ff837e68661ea6200a98"
DIGEST = "baf63aceadeedcb6ff193183130080760e9a9068598963ab3324c26eddc37233"
FIXTURE = "ff0296d00e5e4184"
TRAIN, DEV, TEST, DISCARD = 0, 1, 2, -1
COUNTS = {TRAIN: 331, DEV: 101, TEST: 101, DISCARD: 912}
GROUPS = [
    {0,3,5,9,11,12,15,16,17,19,22,23,24,26,28,29,30,31,37,38,41,42,46,50,51,55,56},
    {1,2,7,18,25,36,40,43,45,47,49,52,53,57,59,60},
    {4,6,8,10,13,20,21,32,33,34,35,39,44,48,54,58}]
HERE = Path(__file__).parent


def assign(people, groups=GROUPS):
    """{call: (caller, agent)} -> {call: fold}. A call is kept only if both people share a fold."""
    fold = {p: k for k, g in enumerate(groups) for p in g}
    return {s: fold[u] if fold[u] == fold[v] else DISCARD
            for s, (u, v) in sorted(people.items()) if s != FIXTURE}


def digest(folds):
    return hashlib.sha256("".join(f"{s},{k}\n" for s, k in sorted(folds.items())).encode()).hexdigest()


def check_isolation(folds, people, recordings):
    """Fail if a person (in either role) or a recording hash appears in two kept folds."""
    where = defaultdict(set)
    for s, k in folds.items():
        if k == DISCARD: continue
        for p in people[s]: where["person", p].add(k)
        for h in recordings.get(s, ()): where["recording", h].add(k)
    bad = [key for key, ks in where.items() if len(ks) > 1]
    if bad: raise ValueError(f"{bad[0][0]} shared between folds: {bad}")


def search_groups(people):
    """Repeat the label-free seed search that produced GROUPS."""
    ids = {p for pair in people.values() for p in pair}
    best = (-1,)
    for seed in range(4096):
        o = sorted(ids, key=lambda i: hashlib.sha256(f"{seed}:{i}".encode()).digest())
        g = [set(o[:27]), set(o[27:43]), set(o[43:])]
        n = Counter(assign(people, g).values())
        score = min(n[0], 3 * n[1], 3 * n[2])
        if score > best[0]: best = score, seed, g
    return best[1:]


def read_locked():
    folds = {s: int(k) for s, k in csv.reader((HERE / "split.csv").open())}
    if digest(folds) != DIGEST: raise ValueError("split.csv does not match the locked hash")
    return folds


def git(data, *args, **k):
    return subprocess.run(["git", "-C", str(data), *args], check=True, text=True, capture_output=True, **k).stdout


def main(data):
    if not Path(data).exists():
        subprocess.run(["git", "clone", "-q", "--filter=blob:none", "--no-checkout", URL, data], check=True)
    git(data, "sparse-checkout", "set", "--no-cone", "/data/metadata/")
    git(data, "checkout", "-q", "--detach", REV)
    people = {}
    for f in Path(data, "data/metadata").glob("*.json"):
        m = json.loads(f.read_text())
        people[f.stem] = m["caller"]["speaker_id"], m["agent"]["speaker_id"]
    folds = assign(people)
    assert Counter(folds.values()) == COUNTS and digest(folds) == DIGEST
    assert search_groups(people) == (2393, GROUPS)
    # Git's hash of each whole WAV file, read from the tree without downloading audio.
    tree = [l.split() for l in git(data, "ls-tree", "-r", "HEAD", "data/audio").splitlines()]
    recordings = defaultdict(list)
    for _, _, blob, path in tree: recordings[Path(path).stem].append(blob)
    assert all(len(recordings[s]) == 2 for s in folds)
    check_isolation(folds, people, recordings)
    (HERE / "split.csv").write_text("".join(f"{s},{k}\n" for s, k in sorted(folds.items())))
    paths = "".join(f"/data/transcript/{s}.json\n" for s, k in folds.items() if k in (TRAIN, DEV))
    git(data, "sparse-checkout", "set", "--no-cone", "--stdin", input="/data/metadata/\n" + paths)
    assert len(list(Path(data, "data/transcript").glob("*.json"))) == COUNTS[TRAIN] + COUNTS[DEV]
    print("source", REV, "\nsplit ", digest(folds))
    for name, k in ("train", TRAIN), ("development", DEV), ("test (locked)", TEST), ("discarded", DISCARD):
        ids = {p for s in folds if folds[s] == k for p in people[s]}
        print(f"{name:14}{COUNTS[k]:5} calls  {len(ids)} people")
    print("no person or WAV file is shared between train, development and test; test transcripts not on disk")


if __name__ == "__main__":
    main(sys.argv[1])
