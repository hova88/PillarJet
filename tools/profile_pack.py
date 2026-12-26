"""Compare stable CPU packers on exactly the same manifest."""

import argparse
import time
from pathlib import Path

import numpy as np

from pillarjet import data, packing


def main():
    a = argparse.ArgumentParser(description=__doc__)
    a.add_argument("manifest", type=Path)
    args = a.parse_args()
    frames = data.Frames(args.manifest)
    packing.build()
    packing.kernel()
    dt = []
    for i in range(len(frames)):
        p, _ = frames.raw(i)
        start = time.perf_counter()
        ref = data.pack(p)
        mid = time.perf_counter()
        out = packing.pack(p)
        end = time.perf_counter()
        dt.append([mid - start, end - mid])
        np.testing.assert_allclose(ref[0], out[0], rtol=0, atol=2e-5)
        for a, b in zip(ref[1:], out[1:]):
            np.testing.assert_array_equal(a, b)
    old, new = np.median(dt, axis=0) * 1e3
    print(
        f"{len(dt)} frames | NumPy {old:.3f} ms | Native {new:.3f} ms | {old / new:.2f}x"
    )


if __name__ == "__main__":
    main()
