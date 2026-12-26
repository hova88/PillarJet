# Dataset guide

## One frame

Every backend writes the same two files, `train.jsonl` and `val.jsonl`, in one dataset directory. Store one JSON object per line. Paths are relative to the manifest. Every row pairs one scan with all labeled boxes in that scan.

```json
{"points":"route01/000001.bin","dz":0.32,"boxes":[["car",12.1,-2.4,0.48,4.35,1.82,1.60,0.15],["pedestrian",8.2,3.1,0.55,0.60,0.58,1.74,-1.1]]}
```

| Field | Contract |
|---|---|
| points | Little-endian float32 XYZI, 16 bytes per point, no header. A numeric N by 4 NumPy .npy file also works |
| dz | Optional translation added to both point z and label center z. Default zero |
| boxes | Arrays of class name, x, y, z, length, width, height and yaw |
| class | car, truck, bus, bicycle, pedestrian |
| axes | Right-handed vehicle frame, x forward, y left, z up. Distances in metres |
| heading | Radians counterclockwise from +x toward +y. Length follows heading, width is perpendicular |
| origin | Geometric center of the 3D cuboid. Convert a bottom label with center_z = bottom_z + height / 2 |

The model consumes geometry. The fourth float is retained for interoperability. The single-sweep age feature is zero. Set intensity to zero when unavailable. Negative examples must have an explicit empty boxes array. Unlabeled objects are treated as background.

## Bring your own LiDAR

1. Choose a common ego frame near the vehicle center. Transform every synchronized LiDAR return with its calibrated rigid transform. Motion-compensate to the reference timestamp before merging. Never concatenate sensor-local clouds.
2. Transform annotation centers with the same transform. Transform their direction vectors with rotation alone. Recover yaw with atan2 of the resulting y and x. Use upright boxes and level the scene first if roll or pitch is appreciable.
3. Estimate local ground under the ego vehicle. If ground is at -0.32 m, record dz of 0.32. In the example the car center becomes 0.80 m. If you already raised points and labels, write dz of zero. Measure several slopes and flat areas. Inspect the hard-coded vehicle footprint in [the encoder](../native/fast_pillar.cu) and [training packer](../pillarjet/data.py) together.
4. Split by drive, location or day before sampling frames. Adjacent frames from one stationary scene make misleading validation data. Keep a third held-out drive for final inspection.
5. Export and validate. This example converts one sensor-local scan in memory. R maps sensor axes into ego axes. The sample label is already in the ego frame.

```python
import json
from pathlib import Path
import numpy as np

out = Path("data/site")
out.mkdir(parents=True, exist_ok=True)
points = np.load("sensor.npy")  # N by 3 or 4
R = np.load("rotation.npy")     # 3 by 3
t = np.load("translation.npy").reshape(3)
xyz = points[:, :3] @ R.T + t
xyzi = np.column_stack((xyz, np.zeros(len(xyz))))
xyzi.astype("<f4").tofile(out / "frame0001.bin")
row = {"points": "frame0001.bin", "dz": 0.32,
       "boxes": [["car", 12.1, -2.4, 0.48, 4.35, 1.82, 1.60, 0.15]]}
with (out / "train.jsonl").open("a") as f:
    print(json.dumps(row, allow_nan=False), file=f)
```

Repeat for each frame and create val.jsonl from the held-out split. Inspect a few labels and heading strokes before training.

```bash
python3 -m pillarjet.inspect data/site/train.jsonl --save runs/labels
python3 -m pillarjet.inspect data/site/val.jsonl
```

## nuScenes

Obtain the dataset under its [own terms](https://www.nuscenes.org/nuscenes). Use a separate conversion environment with [nuscenes-devkit](https://github.com/nutonomy/nuscenes-devkit). The root contains the version directory, samples and maps.

```bash
pip install nuscenes-devkit
for split in train val; do
  python tools/convert.py nuscenes /datasets/nuscenes data/nusc "$split" --version v1.0-mini
done
```

Use v1.0-trainval for full training. Mini uses mini_train and mini_val. Each keyframe uses LIDAR_TOP. The SDK provides sensor-frame boxes. Both clouds and boxes go through the calibrated sensor-to-ego transform. Width and length are reordered. The converter keeps cars, trucks, buses, bicycles and human pedestrians with LiDAR returns. Other categories have no positive targets.

## Waymo Open Dataset

Use [v1 perception TFRecords](https://waymo.com/open/download/) and the corresponding [official SDK](https://github.com/waymo-research/waymo-open-dataset). Follow its TensorFlow compatibility instructions in a separate x86 conversion environment. The converter expects the four-result frame_utils parser and keep_polar_features support. It does not read v2 Parquet. Place only training shards in one directory and validation shards in another. The split argument names the output and does not inspect shard provenance.

```bash
python tools/convert.py waymo /datasets/wod/training data/wod train
python tools/convert.py waymo /datasets/wod/validation data/wod val
```

The SDK projects first returns from all lasers into vehicle coordinates. The converter retains XYZ and intensity. The coarse vehicle category maps to car, cyclist to bicycle and pedestrian to pedestrian. Signs are skipped. This loses truck and bus supervision. Avoid combining that mapping with fine-grained vehicle labels without deciding on a consistent taxonomy. Inspect the ground reference and add `--dz METRES` when necessary. Both adapters accept `--limit 50` for a trial in a fresh output directory. Converters refuse to overwrite an existing manifest.

## Before long runs

Run the inspector on both splits. Examine examples near the crop edge. Validate point units, label density, yaw, local ground and class counts before increasing worker count. Empty scans, incompatible shapes and unknown labels fail early. Keep raw data and access credentials out of Git.
