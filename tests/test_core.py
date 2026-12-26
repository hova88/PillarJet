import unittest
from types import SimpleNamespace

import numpy as np
import torch

from pillarjet.data import pack, parse, targets
from pillarjet.evaluate import match
from pillarjet.network import PillarJet
from pillarjet.ros import unpack
from pillarjet.train import loss


class TestContract(unittest.TestCase):
    def test_packing(self):
        p = np.tile(np.array([4.0, 0.0, 0.2, 1.0], "f4"), (33, 1))
        p[-1, 2] = 4.0
        f, idx, cells = pack(p)
        self.assertEqual(cells.tolist(), [144 * 288 + 121])
        self.assertEqual(len(f), 32)
        self.assertAlmostEqual(f[:, 2].max(), 0.2)
        self.assertTrue((f[:, 3] == 0).all())
        self.assertEqual(len(pack(p[:2])[0]), 3)

    def test_center(self):
        b = parse([["truck", 8.0, -4.0, 1.0, 6.0, 2.0, 2.0, 0.4]])
        heat, r = targets(b)
        self.assertEqual(heat[1, 29, 36], 1)
        u, v, z, w, l, h, s, c = r[:, 29, 36]
        self.assertAlmostEqual((36 + u - 24) * 0.64, 8.0)
        self.assertAlmostEqual((29 + v - 36) * 0.64, -4.0)
        np.testing.assert_allclose(np.exp([l, w, h]), [6, 2, 2])
        self.assertAlmostEqual(-np.arctan2(s, c) - np.pi / 2, 0.4, places=5)

    def test_one_match(self):
        b = parse([["car", 8.0, 0.0, 1.0, 4.0, 2.0, 2.0, 0.0]])
        p = np.array([[8.0, 0, 1, 4, 2, 2, 0, 0.9, 0]] * 2)
        self.assertEqual(match(p, b, 1)[0].tolist(), [1, 1, 0])

    def test_empty_labels(self):
        heat, r = targets(parse([]))
        self.assertEqual(heat.sum() + r.sum(), 0)
        outputs = [
            torch.zeros(1, c, 72, 72, requires_grad=True) for c in [5, 2, 1, 3, 2]
        ]
        value = loss(outputs, torch.from_numpy(heat[None]), torch.from_numpy(r[None]))
        value.backward()
        self.assertTrue(torch.isfinite(value))

    def test_padded_cloud(self):
        fields = [
            SimpleNamespace(name=k, offset=i * 4, datatype=7, count=1)
            for i, k in enumerate("xyz")
        ]
        m = SimpleNamespace(
            height=2,
            width=1,
            row_step=20,
            point_step=16,
            fields=fields,
            is_bigendian=True,
            data=np.arange(10, dtype=">f4").tobytes(),
        )
        self.assertEqual(unpack(m).tolist(), [[0, 1, 2, 0], [5, 6, 7, 0]])

    def test_encode(self):
        f, idx, cells = pack(np.array([[8.0, 0.0, 1.0, 0.0]], "f4"))
        net = PillarJet()
        x = net.encode(*[torch.from_numpy(t) for t in (f, idx, cells)], 1)
        self.assertEqual(tuple(x.shape), (1, 288, 288, 32))
        x.sum().backward()
        self.assertIsNotNone(net.first.weight.grad)

    def test_dense_crop_fails_cleanly(self):
        x, y = np.meshgrid(
            np.arange(-74, 187) * 0.16 + 0.08, np.arange(-125, 125) * 0.16 + 0.08
        )
        p = np.column_stack((x.ravel(), y.ravel(), np.zeros((x.size, 2)))).astype("f4")
        with self.assertRaisesRegex(ValueError, "64000"):
            pack(p)
