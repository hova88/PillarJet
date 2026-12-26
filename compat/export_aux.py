"""Retain the original 0.075 m voxel pitch and 0.6 m decode grid on the smaller canvas."""

from pathlib import Path

import onnx
import tensorrt as t

base = Path(__file__).resolve().parent.parent / "model"
m = onnx.load(str(base / "rpn_centerhead_sim.onnx"))
for x in list(m.graph.input) + list(m.graph.output):
    d = x.type.tensor_type.shape.dim
    assert [q.dim_value for q in d][2:] == [180, 180]
    d[2].dim_value = d[3].dim_value = 80
del m.graph.value_info[:]
onnx.checker.check_model(m)
log = t.Logger(t.Logger.ERROR)
b = t.Builder(log)
net = b.create_network(1)
p = t.OnnxParser(net, log)
assert p.parse(m.SerializeToString()), [p.get_error(i) for i in range(p.num_errors)]
assert net.num_inputs == 1 and net.num_outputs == 36
for x in [net.get_input(0)] + [net.get_output(i) for i in range(net.num_outputs)]:
    x.dtype = t.float16
    x.allowed_formats = 1 << int(t.TensorFormat.LINEAR)
cfg = b.create_builder_config()
cfg.set_flag(t.BuilderFlag.FP16)
cfg.set_memory_pool_limit(t.MemoryPoolType.WORKSPACE, 384 << 20)
cfg.avg_timing_iterations = 1
engine = b.build_serialized_network(net, cfg)
assert engine
rt = t.Runtime(log)
e = rt.deserialize_cuda_engine(engine)
outfile = base / "legacy_80.plan"
for i, x in enumerate(list(m.graph.input) + list(m.graph.output)):
    assert e.get_binding_name(i) == x.name and e.get_binding_dtype(i) == t.float16
    assert tuple(e.get_binding_shape(i)) == tuple(
        d.dim_value for d in x.type.tensor_type.shape.dim
    )
outfile.write_bytes(bytes(engine))
print("ready", outfile)
