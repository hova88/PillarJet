"""Contiguous NumPy arrays across a small C ABI. No Torch or ROS dependency."""

import atexit
import ctypes as c
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]


class Detector:
    def __init__(self, model=ROOT / "model", library=ROOT / "build/libpillarjet.so"):
        lib = self.lib = c.CDLL(str(library))
        array = np.ctypeslib.ndpointer(dtype=np.float32, flags="C_CONTIGUOUS")
        lib.pj_error.restype = c.c_char_p
        lib.pj_load.argtypes = [c.c_char_p]
        lib.pj_run.argtypes = [
            array,
            c.c_int,
            c.c_double,
            c.c_int,
            c.POINTER(c.c_float),
            array,
            c.c_int,
        ]
        if lib.pj_load(str(model).encode()):
            raise RuntimeError(lib.pj_error().decode())
        lib.pj_close.restype = None
        atexit.register(lib.pj_close)

    def __call__(self, points, stamp=None, offset=None, score=0.35):
        p = np.ascontiguousarray(points, dtype="f4")
        if p.ndim != 2 or p.shape[1] != 4:
            raise ValueError("Expected N x 4 XYZI")
        if not 0.1 <= score <= 1:
            raise ValueError("score must be in [0.1,1]")
        dz = c.c_float(0.2 if offset is None else offset)
        out = np.empty((4096, 9), "f4")
        n = self.lib.pj_run(
            p,
            len(p),
            time.monotonic() if stamp is None else stamp,
            offset is None,
            c.byref(dz),
            out,
            len(out),
        )
        if n < 0:
            raise RuntimeError(self.lib.pj_error().decode())
        return out[:n][out[:n, 7] >= score], dz.value
