"""Minimal regression inputs used by CI, never shown as sensor examples."""

import json
from pathlib import Path

import numpy as np

root = Path("build/test-fixture")
root.mkdir(parents=True, exist_ok=True)
for split, x in [("train", 6), ("val", 9)]:
    np.array([[x, 0, 0.5, 1], [x, 0.1, 1, 1], [x, 1, 0, 1]], dtype="<f4").tofile(
        root / (split + ".bin")
    )
    (root / (split + ".jsonl")).write_text(
        json.dumps(
            dict(points=split + ".bin", boxes=[["car", x, 0, 0.75, 4, 1.8, 1.5, 0]])
        )
        + "\n"
    )
