"""Extract labeled nuScenes mini keyframes in ego coordinates with NumPy."""

import json
import math
from collections import defaultdict

import numpy as np


def rotation(q):
    w, x, y, z = np.array(q) / np.linalg.norm(q)
    return np.array(
        [
            [1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y)],
            [2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x)],
            [2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)],
        ]
    )


def convert(root, dest, selected):
    def table(name):
        return {
            x["token"]: x
            for x in json.loads((root / "v1.0-mini" / (name + ".json")).read_text())
        }

    scenes = table("scene")
    samples = table("sample")
    sensors = table("calibrated_sensor")
    poses = table("ego_pose")
    cats = table("category")
    instances = table("instance")
    labels = defaultdict(list)
    for row in table("sample_annotation").values():
        if row["num_lidar_pts"]:
            labels[row["sample_token"]].append(row)
    mapping = {
        "vehicle.car": "car",
        "vehicle.truck": "truck",
        "vehicle.bus": "bus",
        "vehicle.bicycle": "bicycle",
        "human.pedestrian": "pedestrian",
    }
    frames = defaultdict(list)
    for row in table("sample_data").values():
        if row["filename"].startswith("samples/LIDAR_TOP/") and row["is_key_frame"]:
            name = scenes[samples[row["sample_token"]]["scene_token"]]["name"]
            if not selected or name in selected:
                frames[name].append(row)
    if selected and set(selected) - set(frames):
        raise ValueError("Missing scene")
    splits = {"train": [], "val": []}
    for name, rows in sorted(frames.items()):
        folder = dest / name
        folder.mkdir(parents=True, exist_ok=True)
        split = "val" if name in ("scene-0103", "scene-0916") else "train"
        for i, row in enumerate(sorted(rows, key=lambda r: r["timestamp"])):
            cs = sensors[row["calibrated_sensor_token"]]
            p = np.fromfile(root / row["filename"], "<f4").reshape(-1, 5)[:, :4].copy()
            p[:, :3] = p[:, :3] @ rotation(cs["rotation"]).T + cs["translation"]
            file = folder / f"{i:04}.bin"
            p.tofile(file)
            ego = poses[row["ego_pose_token"]]
            R = rotation(ego["rotation"])
            boxes = []
            for ann in labels[row["sample_token"]]:
                category = cats[instances[ann["instance_token"]]["category_token"]][
                    "name"
                ]
                k = mapping.get(".".join(category.split(".")[:2]))
                if not k:
                    continue
                xyz = R.T @ (np.asarray(ann["translation"]) - ego["translation"])
                v = R.T @ rotation(ann["rotation"])[:, 0]
                w, l, h = ann["size"]
                boxes.append([k, *xyz, l, w, h, math.atan2(v[1], v[0])])
            splits[split].append(
                json.dumps(
                    dict(points=str(file.relative_to(dest)), boxes=boxes),
                    allow_nan=False,
                )
            )
        print(name, len(rows), split, flush=True)
    for split, lines in splits.items():
        (dest / (split + ".jsonl")).write_text("".join(s + "\n" for s in lines))
