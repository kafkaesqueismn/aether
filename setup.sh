#!/bin/sh
# Creates the vision process's Python environment and fetches the models. Offline afterwards.
set -eu
cd "$(dirname "$0")"
uv venv -q --allow-existing --python 3.12 .venv
# 1.5.0 was killed (SIGKILL) while loading the model on the development machine; 0.10.35 works.
uv pip install -q --python .venv/bin/python 'mediapipe==0.10.35'
fetch() { # file, path on the model server, checksum
    [ -f "assets/$1" ] || curl -fsSL -o "assets/$1" "https://storage.googleapis.com/mediapipe-models/$2"
    echo "$3  assets/$1" | sha256sum -c --quiet
}
fetch hand_landmarker.task hand_landmarker/hand_landmarker/float16/1/hand_landmarker.task \
    fbc2a30080c3c557093b5ddfc334698132eb341044ccee322ccf8bcf3607cde1
fetch face_landmarker.task face_landmarker/face_landmarker/float16/1/face_landmarker.task \
    64184e229b263107bc2b804c6625db1341ff2bb731874b0bcc2fe6544e0bc9ff
fetch objects.tflite object_detector/efficientdet_lite0/int8/1/efficientdet_lite0.tflite \
    0720bf247bd76e6594ea28fa9c6f7c5242be774818997dbbeffc4da460c723bb
echo "ready: cargo run --release"
