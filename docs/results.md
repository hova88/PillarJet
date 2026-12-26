# Reference measurements

Jetson Orin Nano, L4T 35.4.1, CUDA 11.4, TensorRT 8.5.2. The public five-class bundle processed every LIDAR_TOP keyframe from all ten nuScenes mini scenes. Batch one, automatic height, 0.35 score floor. Wall time starts after reading the cloud and ends after NumPy boxes return. Host transfers, ground estimation, encoding, inference and suppression are included. Disk I/O, engine startup, rendering and ROS are excluded.

| nuScenes mini | Frames | Median | P95 |
|---|---:|---:|---:|
| 0916 | 41 | 38.8 ms | 48.3 ms |
| 1094 | 40 | 38.9 ms | 46.2 ms |
| All scenes | 404 | 38.6 ms | 48.3 ms |

Clocks and thermals were uncontrolled. The gallery runs at 2 Hz, the recorded keyframe rate. Detector latency is independent of playback speed. The Waymo tutorial has three snapshots only. It is excluded from the timing table.

## Labeled validation diagnostic

The validation manifest contains 81 frames from scenes 0103 and 0916. The command below uses the ego-aligned labels and zero fixed vertical translation. Each prediction may claim one unmatched ground-truth center of the same class within one horizontal metre. The threshold is 0.35. This is a local short-range diagnostic. It does not measure 3D IoU, orientation, official mAP or NDS. Training overlap with the upstream checkpoint is unknown.

| Class | TP | FP | FN | Precision | Recall |
|---|---:|---:|---:|---:|---:|
| Car | 696 | 41 | 182 | 94.4% | 79.3% |
| Truck | 32 | 0 | 12 | 100% | 72.7% |
| Bus | 0 | 0 | 0 | — | — |
| Bicycle | 5 | 1 | 11 | 83.3% | 31.3% |
| Pedestrian | 250 | 13 | 376 | 95.1% | 39.9% |

The low bicycle and pedestrian recall merits review. A busy visualization alone is a poor guide to missed objects. The vehicle mask, label taxonomy and single-scan visibility can all affect these counts.

## Training path

On the same 81 validation frames, the stable native packer reduced median CPU packing time from 12.17 to 1.78 ms per scan, approximately 6.8×. Cell IDs and point associations matched exactly. Feature comparisons used absolute tolerance 0.00002 for floating-point reductions. This measurement excludes I/O, target creation and network training.

```bash
python3 -m tools.clips nuscenes
python3 -m tools.benchmark --hz 2 data/demo/nuscenes/scene-*
python3 -m pillarjet.evaluate data/demo/nuscenes/val.jsonl
python3 -m tools.profile_pack data/demo/nuscenes/val.jsonl
```

## Coverage

- CPU training on two nuScenes frames with two validation frames exercised gradient accumulation, full backpropagation, EMA, resume, export, target engine build and local Waymo inference. This is a functional test only. The public weights are unchanged.
- A two-process CPU run exercised DDP. Studio start, resume and export were checked separately.
- CUDA training, multi-GPU performance, official dataset scores, long thermal runs and vehicle integration remain unverified.
