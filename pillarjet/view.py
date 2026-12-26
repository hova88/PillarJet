"""Low overhead BEV preview and JSON Lines output."""

import argparse
import json
import time
from pathlib import Path

import cv2
import numpy as np

from . import CLASSES
from .runtime import ROOT, Detector


def read(p):
    if p.suffix == ".npy":
        return np.load(p, allow_pickle=False)
    if p.suffix == ".bin" and p.stat().st_size % 16 == 0:
        return np.fromfile(p, "<f4").reshape(-1, 4)
    raise ValueError(f"Expected .npy or raw XYZI .bin: {p}")


def render(p, b, dz):
    image = np.full((960, 960, 3), (25, 17, 10), np.uint8)
    for i in range(-30, 31, 5):
        for x, y in [(480 - 21 * i, 0), (0, 669 - 21 * i)]:
            cv2.line(image, (x, y), (x if x else 960, y if y else 960), (43, 32, 21))
    for r in (5, 10, 15, 20, 25, 30):
        cv2.circle(image, (480, 669), 21 * r, (55, 43, 33), 1, cv2.LINE_AA)
        cv2.putText(
            image,
            str(r) + " m",
            (488, 665 - 21 * r),
            0,
            0.4,
            (124, 109, 91),
            1,
            cv2.LINE_AA,
        )
    x, y, z = p[:, :3].T
    mask = (abs(y) < 22.7) & (x > -13.7) & (x < 31.7) & (z + dz > -0.45) & (z + dz < 4)
    u = (480 - y[mask] * 21).astype(int)
    v = (669 - x[mask] * 21).astype(int)
    h = np.clip((z[mask] + dz) * 90, 0, 135).astype("uint8")
    colors = np.stack((113 + h, 89 + h, 66 + h), 1)
    image[v, u] = colors
    if len(u) < 60000:
        v = v.clip(max=958)
        image[v + 1, u] = colors
        image[v, u + 1] = colors
    labels = []
    cv2.fillConvexPoly(
        image,
        np.array([[480, 648], [469, 680], [480, 675], [491, 680]]),
        (255, 231, 186),
    )
    for x, y, z, l, w, h, a, s, k in b:
        col = [
            (191, 244, 61),
            (84, 185, 255),
            (77, 130, 243),
            (255, 142, 191),
            (184, 120, 255),
        ][int(k)]
        c = np.array([480 - 21 * y, 669 - 21 * x])
        f = np.array([-np.sin(a), -np.cos(a)]) * 10.5 * l
        side = np.array([-np.cos(a), np.sin(a)]) * 10.5 * w
        poly = np.int32([c + f + side, c + f - side, c - f - side, c - f + side])
        cv2.polylines(image, [poly], True, col, 2, cv2.LINE_AA)
        cv2.line(
            image,
            tuple(np.int32(c + f * 0.62)),
            tuple(np.int32(c + f)),
            col,
            3,
            cv2.LINE_AA,
        )
        label = f"{CLASSES[int(k)].upper()} {s:.2f}"
        pos = (min(817, max(3, poly[:, 0].min())), max(20, poly[:, 1].min() - 6))
        for dx, dy in (
            (0, 0),
            (0, -20),
            (0, 20),
            (-82, 0),
            (0, -40),
            (0, 40),
            (-82, -20),
        ):
            px, py = max(3, pos[0] + dx), min(952, max(20, pos[1] + dy))
            if all(abs(px - a) > 138 or abs(py - b) > 18 for a, b in labels):
                pos = (px, py)
                labels.append(pos)
                break
        else:
            continue
        for color, t in [((20, 15, 10), 4), (col, 1)]:
            cv2.putText(image, label, pos, 0, 0.46, color, t, cv2.LINE_AA)
    return image


def main():
    a = argparse.ArgumentParser(description=__doc__)
    a.add_argument("path", type=Path)
    a.add_argument("--model", type=Path, default=ROOT / "model")
    a.add_argument("--offset", type=float)
    a.add_argument("--score", type=float, default=0.35)
    a.add_argument("--save", type=Path)
    a.add_argument("--headless", action="store_true")
    a.add_argument("--loop", action="store_true")
    a.add_argument("--hz", type=float, default=10.0)
    args = a.parse_args()
    files = (
        sorted(f for f in args.path.iterdir() if f.suffix in (".npy", ".bin"))
        if args.path.is_dir()
        else [args.path]
    )
    if not files or args.hz <= 0:
        a.error("Provide scans and a positive frequency")
    if args.save:
        args.save.mkdir(exist_ok=True, parents=True)
    detect = Detector(args.model)
    while True:
        for i, path in enumerate(files):
            p = read(path)
            start = time.perf_counter()
            boxes, dz = detect(p, i / args.hz, args.offset, args.score)
            ms = (time.perf_counter() - start) * 1000
            print(
                json.dumps(
                    dict(frame=i, dz=dz, ms=ms, boxes=boxes.tolist()), allow_nan=False
                ),
                flush=True,
            )
            if args.save or not args.headless:
                image = render(p, boxes, dz)
                if args.save and not cv2.imwrite(str(args.save / f"{i:06}.png"), image):
                    raise IOError("Image write failed")
                if not args.headless:
                    cv2.imshow("PillarJet", image)
                    delay = (
                        max(1, int(1000 * (1 / args.hz - time.perf_counter() + start)))
                        if len(files) > 1
                        else 0
                    )
                    if cv2.waitKey(delay) & 255 in (27, 113):
                        return
        if not args.loop:
            return


if __name__ == "__main__":
    main()
