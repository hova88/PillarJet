# Reference measurements

Jetson Orin Nano, L4T 35.4.1, CUDA 11.4, TensorRT 8.5.2. Single process, batch one, automatic height, score 0.35. Three recorded sequences were replayed from local arrays. Every scan was processed. Wall-clock timing starts after loading each array and stops when the NumPy detections and height offset return. It includes host transfers, alignment, CUDA encoding, inference, decoding and suppression. File I/O, visualization, ROS and engine initialization are excluded.

| Scene | Scans | Median | P95 | Median vertical shift |
|---|---:|---:|---:|---:|
| A | 82 | 48.5 ms | 61.0 ms | +0.317 m |
| B | 200 | 49.3 ms | 58.2 ms | +0.533 m |
| C | 199 | 49.6 ms | 57.2 ms | +0.515 m |
| Pooled | 481 | 49.4 ms | 58.4 ms | +0.517 m |

The engine used the public model weights. The timing run shared the board with other work. Clocks and thermals were not controlled. Results describe this run only. The four-sensor dual-model pipeline has additional work and was excluded. These sequences have no ground-truth annotations. More boxes do not imply higher recall. The gallery samples every fifth frame. Its boxes and heading strokes are predictions.

## Repeat locally

```bash
python3 -m tools.benchmark path/to/scene-a path/to/scene-b path/to/scene-c
python3 -m pillarjet.evaluate build/sample/val.jsonl
```

Each folder should contain ordered XYZI scans only. The benchmark resets temporal alignment between folders. The second command exercises class-aware center matching on synthetic data. For meaningful results, substitute a held-out labeled manifest.

## Validation coverage

- Converted the upstream ONNX pair and reproduced the four published file hashes.
- Loaded the deployment bundle in PyTorch, re-exported it, rebuilt TensorRT and checked detection counts on 27 scans. At 0.35, the 164 prediction rows across these frames matched exactly after sorting, including class, center, dimensions, yaw and confidence. Different TensorRT builds may choose different kernels.
- Ran CPU backpropagation, checkpoint resume, ONNX export, target engine build and native inference with synthetic data.
- Checked the merged-cloud ROS bridge with an isolated master and verified the original header stamp. Compiled the optional C++ vehicle adapter against a local SDK.
- Full dataset training, official nuScenes and Waymo evaluation, multi-GPU throughput, vehicle integration and long-duration thermal tests remain unverified.
