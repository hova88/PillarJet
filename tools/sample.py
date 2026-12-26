"""Render mock highway scans by ray casting. For pipeline tests only."""

import json
import sys
from pathlib import Path

import numpy as np


def scan(boxes, rng):
    az, el = np.meshgrid(
        np.arange(-np.pi, np.pi, 0.003), np.deg2rad(np.linspace(-24, 8, 48))
    )
    dx, dy, dz = np.cos(az.ravel()), np.sin(az.ravel()), np.tan(el.ravel())
    height = 1.78
    distance = np.where(dz < 0, -height / dz, np.inf)
    for _, x, y, z, l, w, h, yaw in boxes:
        c, s = np.cos(yaw), np.sin(yaw)
        direction = np.stack((dx * c + dy * s, -dx * s + dy * c, dz))
        origin = np.array([-x * c - y * s, x * s - y * c, height])
        for low, high in [
            ([-l / 2, -w / 2, 0.15], [l / 2, w / 2, 0.91]),
            ([-1.65, -0.79, 0.91], [1.0, 0.79, h]),
        ]:
            t1 = (low - origin)[:, None] / direction
            t2 = (high - origin)[:, None] / direction
            near = np.minimum(t1, t2).max(0)
            far = np.maximum(t1, t2).min(0)
            distance = np.minimum(
                distance, np.where((near > 0) & (near < far), near, np.inf)
            )
    keep = (distance < 40) & (rng.random(len(dx)) > 0.08)
    d = distance[keep] + rng.normal(0, 0.015, keep.sum())
    return np.column_stack(
        (dx[keep] * d, dy[keep] * d, height + dz[keep] * d, rng.random(len(d)))
    )


def generate(root):
    root.mkdir(exist_ok=True, parents=True)
    rng = np.random.default_rng(23)
    for split, n in [("train", 8), ("val", 2)]:
        with (root / (split + ".jsonl")).open("w") as f:
            for i in range(n):
                t = i if split == "train" else i + 8
                boxes = [
                    ["car", x + t * v, y, 0.78, 4.5, 1.84, 1.56, a]
                    for x, y, a, v in [
                        (8, 4, 0.12, 0.52),
                        (18, -4, 3.1, -0.48),
                        (-4, -6, 0.1, 0.4),
                        (9, -10, 1.35, 0.05),
                        (16, 12, -1.0, -0.25),
                    ]
                ]
                if split == "val":
                    boxes = boxes[:3]
                name = f"{split}-{i:03}.bin"
                scan(boxes, rng).astype("<f4").tofile(root / name)
                print(json.dumps(dict(points=name, boxes=boxes)), file=f)


if __name__ == "__main__":
    generate(Path(sys.argv[1] if len(sys.argv) > 1 else "data/sample"))
