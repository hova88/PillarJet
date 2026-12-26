"""Reproduce the public bundle from the two upstream Short Range ONNX files."""

import hashlib
import struct
import sys
from pathlib import Path

import numpy as np
import onnx
from onnx import TensorProto as T
from onnx import helper as H
from onnx import numpy_helper as NH
from onnx.numpy_helper import to_array

root = Path(sys.argv[1])
for name, sha in [
    (
        "pts_voxel_encoder.onnx",
        "2226334c931a4335e49a15bdf82e124c91022a778a92c55de496f03f629de6c7",
    ),
    (
        "pts_backbone_neck_head.onnx",
        "c41d509c6523da69863bfb63d1cc66420952924b6ed4e0d49461f0ceb31b14b9",
    ),
]:
    if hashlib.sha256((root / name).read_bytes()).hexdigest() != sha:
        raise ValueError("Unexpected upstream file " + name)
model = onnx.load(str(root / "pts_voxel_encoder.onnx"))
params = {i.name: to_array(i) for i in model.graph.initializer}
weights = []
for w, bn in zip(
    [params[n.input[1]] for n in model.graph.node if n.op_type == "MatMul"],
    [n for n in model.graph.node if n.op_type == "BatchNormalization"],
):
    scale, bias, mean, var = [params[k] for k in bn.input[1:]]
    eps = next(a.f for a in bn.attribute if a.name == "epsilon")
    fac = scale / np.sqrt(var + eps)
    weights.extend([(w * fac).ravel(), bias - mean * fac])
buf = np.concatenate(weights).astype("<f4")
assert len(buf) == 1232
buf.tofile(root / "short_range.pfn")
np.random.default_rng(473).integers(0, 2**32, size=240, dtype=np.uint32).tofile(
    root / "plane_seeds.bin"
)

m = onnx.load(str(root / "pts_backbone_neck_head.onnx"))
nodes = m.graph.node
params = {v.name: NH.to_array(v) for v in m.graph.initializer}
assert len(nodes) == 425 and nodes[373].name.startswith("/neck/")
weights = []


def put(*arrays):
    for a in arrays:
        assert a.size % 8 == 0 and np.isfinite(a).all()
        weights.append(np.ascontiguousarray(a, dtype="<f2").ravel())


def get(i, j=1):
    return params[nodes[i].input[j]]


for s, group in enumerate([[0, 28, 56], [98, 126, 154], [196, 224], [278], [332]]):
    c = 32 if not s else 192
    if s:
        k = group[0] - 1
        p = f"backbone.downsample_layers.{s}.0."
        put(
            params[p + "weight"],
            params[p + "bias"],
            get(k).transpose(0, 2, 3, 1),
            get(k, 2),
        )
    for k in group:
        assert get(k).shape == (c, 1, 7, 7) and get(k + 13).shape == (c, c * 4)
        assert NH.to_array(nodes[k + 7].attribute[0].t) == np.float32(1e-6)
        gamma = get(k + 26).reshape(c)
        put(
            get(k)[:, 0, :, :].transpose(1, 2, 0),
            get(k, 2),
            get(k + 11),
            get(k + 12),
            get(k + 13).T,
            get(k + 14, 0),
            (get(k + 23) * gamma[None, :]).T,
            get(k + 24, 0) * gamma,
        )
    if s >= 2:
        put(params[f"backbone.norm{s}.weight"], params[f"backbone.norm{s}.bias"])
w = np.concatenate(weights)
assert np.isfinite(w).all()
(root / "convnext.bin").write_bytes(
    struct.pack("<II", 0x43504E31, len(w)) + w.tobytes()
)
print("backbone", len(w), flush=True)


def make(size):
    assert size % 16 == 0
    x = []
    layers = []
    for i, k in enumerate([373, 375, 378]):
        name = f"f{i + 2}"
        side = size >> (i + 2)
        x.append(H.make_tensor_value_info(name, T.FLOAT16, [1, side, side, 192]))
        layers.append(
            H.make_node("Transpose", [name], [name + "_nchw"], perm=[0, 3, 1, 2])
        )
        layers.append(
            H.make_node("Cast", [name + "_nchw"], [nodes[k].input[0]], to=T.FLOAT)
        )
    end = [
        n
        for n in nodes[373:]
        if "vel/" not in n.name and "Gather_5" not in n.name and n.output[0] != "vel"
    ]
    # Discard any unreachable constants and unused heads.
    outputs = [
        H.make_tensor_value_info(n, T.FLOAT, [1, c, size // 4, size // 4])
        for n, c in zip(("heatmap", "reg", "height", "dim", "rot"), (5, 2, 1, 3, 2))
    ]
    wanted = set(n.name for n in outputs)
    keep = []
    for node in reversed(layers + end):
        if wanted.intersection(node.output):
            keep.append(node)
            wanted.update(node.input)
    graph = H.make_graph(
        keep[::-1],
        "ShortRangeHead",
        x,
        outputs,
        [t for t in m.graph.initializer if t.name in wanted],
    )
    model = H.make_model(graph, opset_imports=m.opset_import)
    model.ir_version = m.ir_version
    onnx.checker.check_model(model)
    path = root / f"head_{size}.onnx"
    onnx.save(model, str(path))
    return path


make(288)
