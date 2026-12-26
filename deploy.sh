#!/usr/bin/env bash
# Run from a clean JetPack 5 development installation.
set -euo pipefail
cd "$(dirname "$0")"
python3 -c 'import numpy,cv2,tensorrt as t; assert t.__version__.split(".")[0]=="8", "Requires TensorRT 8"'
bundle=${1:-model}
if [[ $# == 0 ]]; then
  mkdir -p model
  revision=d71953cdad18da797537d25f36bfff5b8aaa3ccc
  while read -r hash file; do
    if [[ ! -f model/$file ]]; then
      curl -fLsS --connect-timeout 12 --max-time 90 --retry 2 "https://huggingface.co/hova88/PillarJet/resolve/$revision/$file?download=true" -o "model/$file.part"
      echo "$hash  model/$file.part" | sha256sum -c -
      mv "model/$file.part" "model/$file"
    fi
  done < configs/model.sha256
  (cd model && sha256sum -c ../configs/model.sha256)
fi
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release -DVEHICLE=OFF
cmake --build build --parallel "${JOBS:-2}"
python3 tools/engine.py "$bundle"
python3 tools/sample.py build/sample
python3 -m pillarjet.view build/sample/val-000.bin --headless --save build/preview --model "$bundle"
echo "Preview saved to build/preview/000000.png"
