#!/bin/sh
# The one run on sealed data. Usage: final.sh HARNESS_DIR HARNESS_PYTHON
# frozen.sha256 lists the weights, settings and code. Any change stops the run.
# The harness is livekit/eot-bench at 40ecb13606bab9f284b71ae7ab04b6fa2345ceca.
set -eu
here=$(cd "$(dirname "$0")" && pwd)
[ ! -e "$here/final-was-run" ] || { echo "The final test was already run."; exit 1; }
(cd "$here/.." && sha256sum -c --quiet evaluation/frozen.sha256)
[ "$(git -C "$1" rev-parse HEAD)" = 40ecb13606bab9f284b71ae7ab04b6fa2345ceca ]
date -u > "$here/final-was-run"
export PYTHONPATH="$here" HF_HUB_DISABLE_XET=1
cd "$1"
for adapter in SoundOnly SoundAndQuestion; do
  "$2" -m eot_harness predict --path livekit/eot-bench-data --revision ae834af9e9bddf73d1f550c190aaeb99bf31f523 --name en \
    --split validation --adapter "eot_adapter:$adapter" --output-dir "$here/eot-bench" > "$here/$adapter.log" 2>&1 &
done
wait
