"""Check a manifest and optionally draw label overlays on the first frames."""

import argparse
from collections import Counter
from pathlib import Path

import numpy as np

from . import CLASSES
from .data import Frames, pack, targets


def main():
    a = argparse.ArgumentParser(description=__doc__)
    a.add_argument("manifest")
    a.add_argument("--save", type=Path)
    a.add_argument("--limit", type=int, default=16)
    args = a.parse_args()
    frames = Frames(args.manifest)
    counts = Counter()
    centers = 0
    if args.save:
        args.save.mkdir(exist_ok=True, parents=True)
    for i in range(len(frames)):
        p, b = frames.raw(i)
        pack(p)
        centers += int((targets(b)[0] == 1).sum())
        counts.update(CLASSES[int(k)] for k in b[:, 0])
        if args.save and i < args.limit:
            import cv2

            from .view import render

            boxes = np.column_stack((b[:, 1:], np.ones(len(b)), b[:, 0]))
            if not cv2.imwrite(str(args.save / f"{i:06}.png"), render(p, boxes, 0)):
                raise IOError("Cannot write overlay")
    print("Frames", len(frames), "labels", dict(counts), "supervised centers", centers)


if __name__ == "__main__":
    main()
