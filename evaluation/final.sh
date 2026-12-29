#!/bin/sh
# The one run on sealed data. Usage: final.sh WEIGHTS_DIR HARNESS_DIR HARNESS_PYTHON
# WEIGHTS_DIR holds trunk.pt, question.pt and the word files that frozen.sha256 lists. Any change stops the run.
# The harness is livekit/eot-bench at 40ecb13606bab9f284b71ae7ab04b6fa2345ceca.
set -eu
here=$(cd "$(dirname "$0")" && pwd)
[ ! -e "$here/final-was-run" ] || { echo "The final test was already run."; exit 1; }
(cd "$here/.." && sha256sum -c --quiet evaluation/frozen.sha256)
(cd "$1" && sha256sum -c --quiet "$here/frozen-weights.sha256")
[ "$(git -C "$2" rev-parse HEAD)" = 40ecb13606bab9f284b71ae7ab04b6fa2345ceca ]
date -u > "$here/final-was-run"
export BEAT_TRUNK="$1/trunk.pt" BEAT_QUESTION="$1/question.pt" BEAT_WORDS="$1" PYTHONPATH="$here"
cd "$2"
for adapter in SoundOnly SoundAndQuestion; do
  "$3" -m eot_harness predict --path livekit/eot-bench-data --revision ae834af9e9bddf73d1f550c190aaeb99bf31f523 --name en \
    --split validation --adapter "eot_adapter:$adapter" --output-dir "$here/eot-bench" > "$here/$adapter.log" 2>&1 &
done
wait
