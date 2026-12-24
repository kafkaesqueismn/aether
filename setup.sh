#!/bin/sh
# Creates the vision process's Python environment and fetches the models. Offline afterwards.
set -eu
cd "$(dirname "$0")"
uv venv -q --allow-existing --python 3.12 .venv
# 1.5.0 was killed (SIGKILL) while loading the model on the development machine; 0.10.35 works.
uv pip install -q --python .venv/bin/python 'mediapipe==0.10.35' 'onnxruntime==1.32.0'
fetch() { # file, address, checksum
    [ -f "assets/$1" ] || curl -fsSL -o "assets/$1" "$2"
    echo "$3  assets/$1" | sha256sum -c --quiet
}
google=https://storage.googleapis.com/mediapipe-models
hf=https://huggingface.co
fetch hand_landmarker.task $google/hand_landmarker/hand_landmarker/float16/1/hand_landmarker.task \
    fbc2a30080c3c557093b5ddfc334698132eb341044ccee322ccf8bcf3607cde1
fetch face_landmarker.task $google/face_landmarker/face_landmarker/float16/1/face_landmarker.task \
    64184e229b263107bc2b804c6625db1341ff2bb731874b0bcc2fe6544e0bc9ff
fetch person.tflite $google/image_segmenter/selfie_multiclass_256x256/float32/1/selfie_multiclass_256x256.tflite \
    c6748b1253a99067ef71f7e26ca71096cd449baefa8f101900ea23016507e0e0
fetch objects.onnx $hf/onnx-community/dfine_s_obj365-ONNX/resolve/a61e4cdfe4f9d3188a305d91e37dbf38688ffbb8/onnx/model.onnx \
    372feaa33ac6ba67d7df8589628f6abc395b3c6981c4edc70dfcfe2949751120
fetch clip.onnx $hf/Xenova/clip-vit-base-patch32/resolve/6b7c523703ae26e39be4b03774966f8571c7f523/onnx/vision_model_quantized.onnx \
    583fd1110a514667812fee7d684952aaf82a99b959760c8d7dca7e0ab9839299
echo "ready: cargo run --release"
