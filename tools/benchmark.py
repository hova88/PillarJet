"""Measure the detector call with rendering and disk I/O outside the timer."""

import argparse
import json
import time
from pathlib import Path

import numpy as np

from pillarjet.runtime import ROOT, Detector
from pillarjet.view import read

a = argparse.ArgumentParser(description=__doc__)
a.add_argument("folders", nargs="+", type=Path)
a.add_argument("--model", default=ROOT / "model")
a.add_argument("--hz", type=float, default=10.0)
args = a.parse_args()
if args.hz <= 0:
    a.error("Expected positive Hz")
det = Detector(args.model)
all_ms = []
for folder in args.folders:
    files = sorted(f for f in folder.iterdir() if f.suffix in (".bin", ".npy"))
    if not files:
        a.error("No scans")
    times = []
    for i, f in enumerate(files):
        p = read(f)
        t = time.perf_counter()
        boxes, dz = det(p, i / args.hz)
        times.append(1000 * (time.perf_counter() - t))
    print(
        json.dumps(
            dict(
                frames=len(files),
                median_ms=np.median(times),
                p95_ms=np.percentile(times, 95),
            )
        )
    )
    all_ms += times
print(
    json.dumps(
        dict(
            total=len(all_ms),
            median_ms=np.median(all_ms),
            p95_ms=np.percentile(all_ms, 95),
        )
    )
)
