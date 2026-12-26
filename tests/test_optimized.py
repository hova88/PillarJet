import unittest

import numpy as np

from pillarjet import packing
from pillarjet.data import pack
from pillarjet.studio import directory
from tools.mini import rotation


class Native(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        packing.build()

    def test_equivalence(self):
        rng = np.random.default_rng(7)
        points = rng.uniform([-20, -24, -5, 0], [36, 24, 6, 1], (40000, 4)).astype("f4")
        points[:60] = [9, 3, 0, 1]
        points[32:60, 2] = 2
        points[-1, 0] = np.nan
        ref = pack(points)
        out = packing.pack(points)
        np.testing.assert_allclose(ref[0], out[0], rtol=0, atol=2e-5)
        for a, b in zip(ref[1:], out[1:]):
            np.testing.assert_array_equal(a, b)

    def test_invalid(self):
        for a in [np.zeros((10, 3)), np.zeros((0, 4)), np.zeros((4, 4))]:
            with self.assertRaises(ValueError):
                packing.pack(a)

    def test_rotation(self):
        np.testing.assert_allclose(
            rotation([1, 0, 0, 1]) @ [1, 0, 0], [0, 1, 0], atol=1e-6
        )

    def test_studio_names(self):
        for s in ["..", "a/b", "a b", "/tmp", "-x", ""]:
            with self.assertRaises(ValueError):
                directory(s)
