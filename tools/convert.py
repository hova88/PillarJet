"""Materialize keyframes into a portable XYZI + 3D centers manifest."""

import argparse
import json
import math
from pathlib import Path

import numpy as np


def nuscenes(args):
    from nuscenes.nuscenes import NuScenes
    from nuscenes.utils.data_classes import LidarPointCloud
    from nuscenes.utils.splits import create_splits_scenes
    from pyquaternion import Quaternion

    db = NuScenes(version=args.version, dataroot=str(args.root), verbose=False)
    splits = create_splits_scenes()
    split = ("mini_" if "mini" in args.version else "") + args.split
    scenes = set(splits[split])
    mapping = {
        "vehicle.car": "car",
        "vehicle.truck": "truck",
        "vehicle.bus": "bus",
        "vehicle.bicycle": "bicycle",
        "human.pedestrian": "pedestrian",
    }
    for sample in db.sample:
        if db.get("scene", sample["scene_token"])["name"] not in scenes:
            continue
        token = sample["data"]["LIDAR_TOP"]
        lidar = db.get("sample_data", token)
        cs = db.get("calibrated_sensor", lidar["calibrated_sensor_token"])
        cloud = LidarPointCloud.from_file(str(db.get_sample_data_path(token)))
        rot = Quaternion(cs["rotation"])
        translation = np.array(cs["translation"])
        cloud.rotate(rot.rotation_matrix)
        cloud.translate(translation)
        boxes = []
        for box in db.get_sample_data(token)[1]:
            k = mapping.get(".".join(box.name.split(".")[:2]))
            if not k or not db.get("sample_annotation", box.token)["num_lidar_pts"]:
                continue
            box.rotate(rot)
            box.translate(translation)
            v = box.orientation.rotation_matrix[:, 0]
            w, l, h = box.wlh
            boxes.append([k, *box.center, l, w, h, math.atan2(v[1], v[0])])
        yield cloud.points.T, boxes


def waymo(args):
    import tensorflow as tf
    from waymo_open_dataset import dataset_pb2
    from waymo_open_dataset.utils import frame_utils

    files = sorted(args.root.rglob("*.tfrecord*"))
    if not files:
        raise FileNotFoundError("No v1 perception TFRecords")
    mapping = {1: "car", 2: "pedestrian", 4: "bicycle"}
    for file in files:
        for data in tf.data.TFRecordDataset(str(file), compression_type=""):
            frame = dataset_pb2.Frame.FromString(data.numpy())
            ranges, projections, _, pose = (
                frame_utils.parse_range_image_and_camera_projection(frame)
            )
            points, _ = frame_utils.convert_range_image_to_point_cloud(
                frame, ranges, projections, pose, ri_index=0, keep_polar_features=True
            )
            p = np.concatenate(points, axis=0)[:, [3, 4, 5, 1]]
            boxes = []
            for label in frame.laser_labels:
                if label.type not in mapping or label.num_lidar_points_in_box == 0:
                    continue
                b = label.box
                boxes.append(
                    [
                        mapping[label.type],
                        b.center_x,
                        b.center_y,
                        b.center_z,
                        b.length,
                        b.width,
                        b.height,
                        b.heading,
                    ]
                )
            yield p, boxes


def main():
    a = argparse.ArgumentParser(description=__doc__)
    a.add_argument("kind", choices=["nuscenes", "waymo"])
    a.add_argument("root", type=Path)
    a.add_argument("output", type=Path)
    a.add_argument("split", choices=["train", "val"])
    a.add_argument("--version", default="v1.0-trainval")
    a.add_argument("--dz", type=float, default=0.0)
    a.add_argument("--limit", type=int)
    args = a.parse_args()
    out = args.output
    out.mkdir(exist_ok=True, parents=True)
    manifest = out / (args.split + ".jsonl")
    if manifest.exists():
        raise FileExistsError(manifest)
    source = nuscenes(args) if args.kind == "nuscenes" else waymo(args)
    count = 0
    tmp = manifest.with_suffix(".tmp")
    with tmp.open("w") as f:
        for points, boxes in source:
            name = f"{args.split}-{count:08d}.bin"
            points.astype("<f4").tofile(out / name)
            labels = [[k, *map(float, values)] for k, *values in boxes]
            print(
                json.dumps(
                    dict(points=name, boxes=labels, dz=args.dz), allow_nan=False
                ),
                file=f,
            )
            count += 1
            if count == args.limit:
                break
    if count == 0:
        raise ValueError("No records matched")
    tmp.replace(manifest)
    print(count, manifest)


if __name__ == "__main__":
    main()
