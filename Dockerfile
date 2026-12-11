# Training image: Ultralytics at a fixed version, plus the tools its TFLite export needs.
#
# Why not use ultralytics/ultralytics:latest directly:
# - No Ultralytics image contains the export tools (onnx2tf, TensorFlow...). Ultralytics installs
#   them on the first export, at whatever version is current that day, and only when the container
#   runs as root. Installed here once, at fixed versions, the export is the same on every machine.
# - From 8.4.83 on, format="tflite" is replaced by Google's LiteRT. 8.4.82 is the last version with
#   the TFLite export the app was built and checked with. Moving to LiteRT means checking the model
#   in the app again.
#
# Built by docker compose (docker compose up -d --build). The base image depends on the machine;
# set it in .env (see .env.example):
#   ultralytics/ultralytics:8.4.82-arm64   Mac (Apple Silicon), the default
#   ultralytics/ultralytics:8.4.82-cpu     Linux without NVIDIA GPU
#   ultralytics/ultralytics:8.4.82         Linux with an NVIDIA GPU

ARG BASE_IMAGE=ultralytics/ultralytics:8.4.82-arm64
FROM ${BASE_IMAGE}

# The versions Ultralytics 8.4.82 asks for when exporting, as resolved on 2026-12-11.
RUN pip install --no-cache-dir \
        "tensorflow==2.19.0" \
        "tf_keras==2.19.0" \
        "onnx==1.22.0" \
        "onnx2tf==1.28.8" \
        "onnxruntime==1.32.0" \
        "onnxslim==0.1.99" \
        "onnx_graphsurgeon==0.6.1" \
        "sng4onnx==2.0.1" \
        "ai-edge-litert==2.4.1"

# The container runs as the user of the host (TRAINER_USER), who has no name in the image.
# PyTorch asks for one; this answers it.
ENV USER=trainer
