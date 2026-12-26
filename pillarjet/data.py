"""Portable manifests, stable pillar packing and center targets."""

import json
from pathlib import Path

import numpy as np

from . import CLASSES

SIDE = 288


def pack(p, inner=False):
    x, y, z = p[:, :3].T
    ay = np.abs(y)
    ego = (
        ((x >= -1) & (x <= 2) & (ay <= 1))
        | ((x >= -1) & (x <= 1.5) & (ay <= 2) & (z >= 1.86))
        | ((x >= 0.5) & (x <= 1) & (ay <= 1.5) & (z >= 0.76) & (z <= 1.46))
    )
    valid = (~ego) & (z >= -3) & (z < 5) & (np.abs(x) < 36) & (ay < 26)
    xyz = p[valid, :3]
    grid = (xyz[:, :2] / 0.16 + 224).astype("i4") - [128, 80]
    mask = ((grid >= 0) & (grid < SIDE)).all(1)
    grid, xyz = grid[mask], xyz[mask]
    keys = grid[:, 1] * SIDE + grid[:, 0]
    order = keys.argsort(kind="stable")
    cells, start, count = np.unique(keys[order], return_index=True, return_counts=True)
    if len(cells) > 64000:
        if inner:
            raise ValueError("More than 64000 active pillars inside the output crop")
        return pack(p[(x >= -12) & (x <= 30) & (ay <= 20)], inner=True)
    if not len(cells):
        raise ValueError("No valid pillars")
    keep = np.arange(len(keys)) - np.repeat(start, count) < 32
    order = order[keep]
    count = count.clip(max=32)
    index = np.repeat(np.arange(len(count)), count)
    xyz = xyz[order]
    avg = np.add.reduceat(xyz, count.cumsum() - count, axis=0) / count[:, None]
    center = np.empty_like(xyz)
    center[:, :2] = (grid[order] - [96, 144] + 0.5) * 0.16
    center[:, 2] = 1
    feats = np.column_stack(
        (xyz, np.zeros(len(index), "f4"), xyz - avg[index], xyz - center)
    ).astype("f4")
    pad = np.flatnonzero(count < 32)
    return np.pad(feats, ((0, len(pad)), (0, 0))), np.concatenate((index, pad)), cells


def targets(boxes):
    heat = np.zeros((5, 72, 72), "f4")
    reg = np.zeros((8, 72, 72), "f4")
    for k, x, y, z, l, w, h, yaw in boxes:
        if not (-12 <= x <= 30 and abs(y) <= 20 and -3 <= z < 5) or (
            -1 < x < 2 and abs(y) < 1
        ):
            continue
        u, v = x / 0.64 + 24, y / 0.64 + 36
        i, j = int(u), int(v)
        if heat[:, j, i].max() == 1:
            continue
        radius = max(1, min(6, round(min(l, w) / 0.64 * 0.6)))
        a, b = max(0, i - radius), max(0, j - radius)
        patch = heat[int(k), b : j + radius + 1, a : i + radius + 1]
        y0, x0 = np.ogrid[
            b - j : b - j + patch.shape[0], a - i : a - i + patch.shape[1]
        ]
        np.maximum(
            patch,
            np.exp(-(x0 * x0 + y0 * y0) / (2 * ((radius * 2 + 1) / 6) ** 2)),
            out=patch,
        )
        reg[:, j, i] = [
            u - i,
            v - j,
            z,
            np.log(w),
            np.log(l),
            np.log(h),
            -np.cos(yaw),
            -np.sin(yaw),
        ]
    return heat, reg


def parse(boxes):
    if any(len(row) != 8 for row in boxes):
        raise ValueError("Expected a class and seven box fields")
    a = np.asarray([[CLASSES.index(k), *row] for k, *row in boxes], dtype="f4").reshape(
        -1, 8
    )
    if len(a) != len(boxes) or not np.isfinite(a).all() or np.any(a[:, 4:7] <= 0):
        raise ValueError("Invalid 3D box")
    return a


def augment(p, b):
    if np.random.random() < 0.5:
        p[:, 1] *= -1
        b[:, 2] *= -1
        b[:, 7] *= -1
    angle = np.random.uniform(-0.25, 0.25)
    c, s = np.cos(angle), np.sin(angle)
    rot = np.array([[c, s], [-s, c]], "f4")
    p[:, :2] = p[:, :2] @ rot
    b[:, 1:3] = b[:, 1:3] @ rot
    b[:, 7] += angle
    scale = np.random.uniform(0.96, 1.04)
    p[:, :3] *= scale
    b[:, 1:7] *= scale


class Frames:
    def __init__(self, path, train=False, native=False):
        self.native = native
        self.root = Path(path).parent
        self.rows = [
            json.loads(line)
            for line in Path(path).read_text().splitlines()
            if line.strip()
        ]
        if not self.rows:
            raise ValueError("Empty manifest")
        self.train = train

    def __len__(self):
        return len(self.rows)

    def raw(self, i):
        row = self.rows[i]
        path = self.root / row["points"]
        if path.suffix == ".npy":
            p = np.load(path, allow_pickle=False).astype("f4")
        elif path.suffix == ".bin" and path.stat().st_size % 16 == 0:
            p = np.fromfile(path, "<f4").reshape(-1, 4)
        else:
            raise ValueError(path)
        if p.ndim != 2 or p.shape[1] != 4:
            raise ValueError(path)
        p[:, 2] += float(row.get("dz", 0))
        b = parse(row["boxes"])
        b[:, 3] += float(row.get("dz", 0))
        return p, b

    def __getitem__(self, i):
        p, b = self.raw(i)
        if self.train:
            augment(p, b)
        if self.native:
            from .packing import pack as native_pack

            return (*native_pack(p), *targets(b))
        return (*pack(p), *targets(b))


def collate(rows):
    import torch

    features, indices, cells, heat, reg = zip(*rows)
    offsets = np.cumsum([0] + list(map(len, cells)))
    data = (
        np.concatenate(features),
        np.concatenate([x + offsets[i] for i, x in enumerate(indices)]),
        np.concatenate([x + i * SIDE**2 for i, x in enumerate(cells)]),
        np.stack(heat),
        np.stack(reg),
    )
    return tuple(torch.from_numpy(x) for x in data)
