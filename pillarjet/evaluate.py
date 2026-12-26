"""End-to-end class-wise center matching on labeled manifests."""

import argparse
import json

import numpy as np

from . import CLASSES
from .data import Frames
from .runtime import ROOT, Detector


def match(pred, truth, radius):
    counts = np.zeros((len(CLASSES), 3), dtype=int)
    free = np.ones(len(truth), dtype=bool)
    for row in sorted(pred, key=lambda r: -r[7]):
        k = int(row[-1])
        idx = np.flatnonzero(free & (truth[:, 0] == k))
        if len(idx):
            distances = np.linalg.norm(truth[idx, 1:3] - row[:2], axis=1)
            if distances.min() <= radius:
                free[idx[distances.argmin()]] = False
                counts[k, 0] += 1
                continue
        counts[k, 1] += 1
    for k in truth[free, 0]:
        counts[int(k), 2] += 1
    return counts


def main():
    a = argparse.ArgumentParser(description=__doc__)
    a.add_argument("manifest")
    a.add_argument("--radius", type=float, default=1.0)
    a.add_argument("--score", type=float, default=0.35)
    a.add_argument("--model", default=ROOT / "model")
    args = a.parse_args()
    frames = Frames(args.manifest)
    model = Detector(args.model)
    stats = np.zeros((len(CLASSES), 3), dtype=int)
    for i in range(len(frames)):
        p, b = frames.raw(i)
        x, y, z = b[:, 1:4].T
        roi = (
            (x >= -12)
            & (x <= 30)
            & (abs(y) <= 20)
            & (z >= -3)
            & (z < 5)
            & ~((x > -1) & (x < 2) & (abs(y) < 1))
        )
        boxes, _ = model(p, offset=0.0, score=args.score)
        stats += match(boxes, b[roi], args.radius)
    for name, (tp, fp, fn) in zip(CLASSES, stats.tolist()):
        print(
            json.dumps(
                dict(
                    label=name,
                    tp=tp,
                    fp=fp,
                    fn=fn,
                    precision=tp / (tp + fp) if tp + fp else None,
                    recall=tp / (tp + fn) if tp + fn else None,
                )
            )
        )


if __name__ == "__main__":
    main()
