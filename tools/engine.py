"""Build a device-local TensorRT 8 engine."""

import sys
from pathlib import Path

import tensorrt as trt


def build(folder):
    path = folder / "head_288.onnx"
    log = trt.Logger(trt.Logger.WARNING)
    builder = trt.Builder(log)
    net = builder.create_network(1)
    parser = trt.OnnxParser(net, log)
    if not parser.parse(path.read_bytes()):
        raise ValueError([parser.get_error(i) for i in range(parser.num_errors)])
    cfg = builder.create_builder_config()
    cfg.set_memory_pool_limit(trt.MemoryPoolType.WORKSPACE, 256 << 20)
    cfg.set_flag(trt.BuilderFlag.FP16)
    cfg.avg_timing_iterations = 1
    engine = builder.build_serialized_network(net, cfg)
    if engine is None:
        raise RuntimeError("TensorRT build failed")
    path.with_suffix(".tmp").write_bytes(bytes(engine))
    path.with_suffix(".tmp").replace(path.with_suffix(".engine"))


if __name__ == "__main__":
    build(Path(sys.argv[1]))
