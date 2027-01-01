#!/bin/bash
# Compile le programme en Release. À lancer depuis le terminal "MSYS2 UCRT64" : bash construire.sh
set -euo pipefail
cd "$(dirname "$0")"

ROOT_DIR="C:/projects/Robot IA Vision"
BODY_MODEL="${ROOT_DIR}/yolo26n.onnx"
TAG_MODEL="${ROOT_DIR}/runs/detect/train-2/weights/best.onnx"

cmake -S . -B build -G Ninja \
  -DCMAKE_BUILD_TYPE=Release \
  -DBODY_MODEL="${BODY_MODEL}" \
  -DTAG_MODEL="${TAG_MODEL}"

cmake --build build -j
echo "Prêt : build/VectorAim.exe"