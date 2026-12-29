#!/bin/sh
# Every check that needs no private data, on a fresh clone: ./check.sh   (Python 3.13, Node 22.18+, Chrome)
set -eu
cd "$(dirname "$0")"
[ -d .venv ] || python3 -m venv .venv
. .venv/bin/activate
pip install -q -r requirements.txt
(cd web && npm ci --silent && npm run build)
(cd bench && npm ci --silent)
python tests/parity.py weights
python tests/test_policy.py
python tests/test_adapter.py
node --test tests/*.test.mjs
node tests/page.mjs
python training/export.py weights/trunk.pt weights/question.pt weights web/public/model
git diff --exit-code --stat web/public/model   # the page ships exactly these weights
curl -sSfLo bench/smart-turn.onnx https://huggingface.co/pipecat-ai/smart-turn-v3/resolve/f766f81d3cfdf7737ac64aad813d91bbfd56bf93/smart-turn-v3.2-cpu.onnx
(cd bench && node run.mjs)
