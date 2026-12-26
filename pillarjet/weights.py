"""Bidirectional, explicit weight layout for native kernels and PyTorch."""

import argparse
import struct
from pathlib import Path

import numpy as np
import torch

from .network import NAMES, PillarJet


def layouts(net):
    def pair(m):
        return [m.weight, m.bias]

    def backbone():
        for i, stage in enumerate(net.stages):
            if i:
                for m in net.down[i - 1]:
                    yield from pair(m)
            for b in stage:
                yield b.depth.weight.permute(2, 3, 0, 1)
                yield b.depth.bias
                for j in (0, 1, 3):
                    yield from pair(b.mix[j])
            if i >= 2:
                yield from pair(net.norm[i - 2])

    return [
        net.first.weight.T,
        net.first.bias,
        net.second.weight.T,
        net.second.bias,
    ], list(backbone())


@torch.no_grad()
def initialize(net, path):
    import onnx

    for tensors, file, dtype, offset in zip(
        layouts(net), ["short_range.pfn", "convnext.bin"], ["<f4", "<f2"], [0, 8]
    ):
        a = np.fromfile(path / file, dtype, offset=offset)
        pos = 0
        for t in tensors:
            t.copy_(torch.from_numpy(a[pos : pos + t.numel()]).view(t.shape))
            pos += t.numel()
        if pos != a.size:
            raise ValueError(file)
    model = onnx.load(str(path / "head_288.onnx"))
    arrays = {v.name: onnx.numpy_helper.to_array(v) for v in model.graph.initializer}
    nodes = [
        n
        for n in model.graph.node
        if n.op_type in ("Conv", "ConvTranspose", "BatchNormalization")
    ]
    head = net.head
    layers = [head.up[0][0], *head.up[1][:2], *head.up[2][:2], head.shared[0]]
    for branch in head.heads:
        layers.extend([branch[0], branch[2]])
    if len(nodes) != len(layers):
        raise ValueError("Expected original Autoware-derived head")
    for layer, node in zip(layers, nodes):
        targets = [
            t for k, t in layer.state_dict().items() if k != "num_batches_tracked"
        ]
        if len(targets) != len(node.input) - 1:
            raise ValueError(node.name)
        for t, key in zip(targets, node.input[1:]):
            t.copy_(torch.tensor(arrays[key]))


@torch.no_grad()
def export(net, path):
    import inspect

    import onnx

    path.mkdir(parents=True, exist_ok=True)
    net.cpu().eval()
    for tensors, file, dtype in zip(
        layouts(net), ["short_range.pfn", "convnext.bin"], ["<f4", "<f2"]
    ):
        a = np.concatenate([t.numpy().ravel() for t in tensors]).astype(dtype)
        if not np.isfinite(a).all():
            raise ValueError("Non-finite weights")
        header = struct.pack("<II", 0x43504E31, a.size) if file.endswith("bin") else b""
        (path / file).write_bytes(header + a.tobytes())
    np.random.default_rng(473).integers(0, 2**32, size=240, dtype=np.uint32).tofile(
        path / "plane_seeds.bin"
    )
    inputs = tuple(torch.zeros(1, d, d, 192, dtype=torch.float16) for d in (72, 36, 18))
    out = path / "head_288.onnx"
    kwargs = (
        {"dynamo": False}
        if "dynamo" in inspect.signature(torch.onnx.export).parameters
        else {}
    )
    torch.onnx.export(
        net.head,
        inputs,
        str(out),
        opset_version=13,
        input_names=["f2", "f3", "f4"],
        output_names=list(NAMES),
        **kwargs,
    )
    onnx.checker.check_model(str(out))
    (path / "head_288.engine").unlink(missing_ok=True)


if __name__ == "__main__":
    a = argparse.ArgumentParser(description=__doc__)
    a.add_argument("checkpoint", type=Path)
    a.add_argument("destination", type=Path)
    args = a.parse_args()
    net = PillarJet()
    state = torch.load(args.checkpoint, map_location="cpu", weights_only=True)
    net.load_state_dict(state.get("ema") or state["model"])
    export(net, args.destination)
