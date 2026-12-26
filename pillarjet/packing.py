"""Build the CPU packer once before starting loader processes."""

import ctypes as c
import os
import subprocess
from functools import lru_cache
from pathlib import Path

import numpy as np

root = Path(__file__).resolve().parents[1]
library = root / "build/libpj_pack.so"


def build():
    source = root / "native/pack.cpp"
    library.parent.mkdir(parents=True, exist_ok=True)
    if library.exists() and library.stat().st_mtime_ns > source.stat().st_mtime_ns:
        return
    tmp = library.with_suffix(f".{os.getpid()}.tmp")
    subprocess.run(
        [
            os.environ.get("CXX", "c++"),
            "-std=c++14",
            "-O3",
            "-march=native",
            "-fPIC",
            "-shared",
            str(source),
            "-o",
            str(tmp),
        ],
        check=True,
    )
    tmp.replace(library)


@lru_cache(None)
def kernel():
    fun = c.CDLL(str(library)).pj_pack
    floats = np.ctypeslib.ndpointer(np.float32, flags=("C_CONTIGUOUS", "ALIGNED"))
    longs = np.ctypeslib.ndpointer(np.int64, flags=("C_CONTIGUOUS", "ALIGNED"))
    fun.argtypes = [floats, c.c_int, floats, longs, longs, c.POINTER(c.c_int)]
    fun.restype = c.c_int
    return fun


def pack(p):
    p = np.require(p, dtype="f4", requirements=["C", "A"])
    if p.ndim != 2 or p.shape[1] != 4 or len(p) > 4000000:
        raise ValueError("Expected at most 4M XYZI rows")
    rows = c.c_int()
    n = len(p) + min(len(p), 64000)
    feat = np.empty((n, 10), "f4")
    idx = np.empty(n, "i8")
    cells = np.empty(288 * 288, "i8")
    k = kernel()(p, len(p), feat, idx, cells, c.byref(rows))
    if k == -2:
        raise MemoryError("Packer allocation failed")
    if k < 0:
        raise ValueError("More than 64000 active pillars inside the output crop")
    if not k:
        raise ValueError("No valid pillars")
    return feat[: rows.value], idx[: rows.value], cells[:k]


if __name__ == "__main__":
    build()
