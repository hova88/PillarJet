# LiDAR clip library

All public examples use nuScenes or Waymo. The repository contains rendered nuScenes illustrations. The loader fetches source data directly from the dataset publishers, checks a pinned SHA-256 digest and keeps scans under the ignored data directory. Review the applicable terms before running the loaders.

## Waymo · road traffic

The [Waymo tutorial recording](https://github.com/waymo-research/waymo-open-dataset/blob/99a4cb3ff07e2fe06c2ce73da001f850f628e45a/tutorial/frames_with_maps.tfrecord) is about 18 MB. It contains three snapshots from one segment spanning about four seconds, sampled two seconds apart. It is a quick installation check, not continuous 10 Hz footage. The loader projects first returns from five lasers into vehicle coordinates and uses the top laser pixel poses for motion compensation. No TensorFlow installation is needed for this example.

```bash
sudo apt-get install -y protobuf-compiler python3-protobuf
python3 -m tools.clips waymo
python3 -m pillarjet.view data/demo/waymo --hz 0.5 --loop
```

Use pip install protobuf inside a virtual environment if the system bindings are unavailable. For longer 10 Hz clips, use a single licensed perception TFRecord segment with [the full converter](data.md) and play the resulting scan folder with --hz 10. Keep Waymo data local and follow [the Waymo terms](https://waymo.com/open/terms/).

## nuScenes · continuous keyframes

The [official mini tutorial](https://www.nuscenes.org/tutorials/nuscenes_tutorial.html) provides a roughly 4 GB archive. Allow at least 5 GB of disk. Only metadata and LIDAR_TOP keyframes are extracted. Each cloud is transformed from the roof sensor to the vehicle frame. Labels are transformed from global into the matching ego pose. The mini training and validation manifests contain 323 and 81 frames respectively.

```bash
python3 -m tools.clips nuscenes
python3 -m pillarjet.view data/demo/nuscenes/scene-0916 --hz 2 --loop
python3 -m pillarjet.view data/demo/nuscenes/scene-1094 --hz 2 --loop
```

Already have the archive extracted? Use `python3 -m tools.clips nuscenes --mini-root /datasets/nuscenes`. For both sources use `python3 -m tools.clips both`. Run one viewer at a time. Q exits the viewer.

| Scene | Frames | Inspect |
|---|---:|---|
| 0916 | 41 | Closely spaced vehicles and box overlap in a parking lot |
| 1094 | 40 | Pedestrians, trucks and mixed traffic at night after rain |
| 0553 | 41 | Crosswalk pedestrians, stroller and large vehicles |
| 0103 | 40 | Turning vehicle and pedestrians near a bicycle rack |
| 0655 | 41 | Large vehicles and partially occluded parked cars |

All ten scenes are available. The gallery uses every 2 Hz keyframe of the two featured scenes and model predictions at 0.35. The Studio label panel shows annotations instead. See [media attribution](../NOTICE.md). No raw sample is published with the model weights.
