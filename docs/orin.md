# Jetson Orin deployment

The reference target is a Jetson Orin Nano running L4T 35.4.1, Ubuntu 20.04, CUDA 11.4, SM 87 and TensorRT 8.5.2. The core depends on CUDA, cuBLASLt, TensorRT and OpenCV. It uses TensorRT 8 binding APIs. TensorRT 10 and JetPack 6 require a port.

## First run

Start from the JetPack 5 development image with CUDA and TensorRT development files installed. Use the system Python that can import NVIDIA TensorRT.

```bash
sudo apt-get update
sudo apt-get install -y build-essential cmake curl libopencv-dev python3-opencv python3-numpy python3-libnvinfer protobuf-compiler python3-protobuf
/usr/local/cuda/bin/nvcc --version
python3 -c 'import cv2,numpy,tensorrt as t; print(t.__version__)'
./deploy.sh
```

The script downloads four files from a pinned [Hub revision](https://huggingface.co/hova88/PillarJet/tree/bd8ac0427853d5ea1a69671399df1402e95373f4), verifies SHA-256, compiles the shared library, builds an FP16 engine locally and renders the three [official Waymo tutorial samples](clips.md) under `build/preview/`. No login, ROS or PyTorch is needed. Subsequent runs reuse verified weights and rebuild the engine. Set `JOBS=1` on a memory-constrained machine.

For offline installation, stage the four files listed in [the manifest](../configs/model.sha256) under `model/` first. If verification fails, move the affected file aside and retry. Keep custom exports in separate directories. Only load engines and checkpoints from trusted sources.

Use `DEMO=none ./deploy.sh` to skip dataset downloads, or `DEMO=nuscenes ./deploy.sh` to use nuScenes mini instead. The latter renders scene-0916. Read the [dataset terms](clips.md) first.

## Viewer

```bash
python3 -m pillarjet.view data/demo/waymo --hz 0.5 --loop
python3 -m pillarjet.view data/demo/waymo/0000.bin --offset 0 --score .35
python3 -m pillarjet.view data/demo/waymo --hz 0.5 --headless --save runs/images > runs.jsonl
```

The arrow marks the ego origin. A short stroke marks the predicted front of each box. Press Q or Escape to stop. Files sort lexicographically. GUI playback aims at the specified frequency. Headless mode runs as fast as possible. Use a separate output directory per sequence. Score cutoffs range from 0.10 to 1.0. Each JSON line contains a frame index, estimated z translation in metres, detector time in milliseconds and boxes.

## Embed

```python
import numpy as np
from pillarjet.runtime import Detector

detect = Detector()
points = np.fromfile("data/demo/waymo/0000.bin", "<f4").reshape(-1, 4)
boxes, dz = detect(points, stamp=1.0, score=0.35)
print(boxes.shape, dz)
```

Pass monotonically increasing sensor seconds. Provide `offset=0.0` for ground-aligned data or a fixed offset to bypass estimation. A timestamp reversal or gap over one second resets the estimator. Use one detector per process because the CUDA encoder owns process-wide buffers. For direct C++ integration see [ShortRange](../native/short_range.h) and [the public row conversion](../native/api.cpp). The raw internal width and angle convention differs from the public API.

For a custom export copied from a training workstation, run `./deploy.sh runs/export` followed by `python3 -m pillarjet.view data/demo/waymo --hz 0.5 --model runs/export --loop`. An engine mismatch calls for rebuilding on that exact target. A missing CUDA compiler usually means the runtime-only image was installed.
