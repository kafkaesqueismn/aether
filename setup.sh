#!/bin/sh
# Creates the vision process's Python environment and fetches the hand model. Offline afterwards.
set -eu
cd "$(dirname "$0")"
uv venv -q --allow-existing --python 3.12 .venv
# 1.5.0 was killed (SIGKILL) while loading the model on the development machine; 0.10.35 works.
uv pip install -q --python .venv/bin/python 'mediapipe==0.10.35'
M=assets/hand_landmarker.task
[ -f $M ] || curl -fsSL -o $M https://storage.googleapis.com/mediapipe-models/hand_landmarker/hand_landmarker/float16/1/hand_landmarker.task
echo "fbc2a30080c3c557093b5ddfc334698132eb341044ccee322ccf8bcf3607cde1  $M" | sha256sum -c --quiet
echo "ready: cargo run --release"
