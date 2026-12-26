"""Project the small Waymo tutorial sequence locally, without TensorFlow."""

import struct
import subprocess
import tempfile
import zlib
from pathlib import Path

import numpy as np


def schema():
    from google.protobuf import descriptor_pb2, descriptor_pool, message_factory

    with tempfile.TemporaryDirectory() as tmp:
        src = Path(__file__).resolve().parent
        out = Path(tmp) / "frame.desc"
        subprocess.run(
            [
                "protoc",
                "-I",
                str(src),
                "--descriptor_set_out=" + str(out),
                str(src / "waymo_demo.proto"),
            ],
            check=True,
        )
        desc = descriptor_pb2.FileDescriptorSet.FromString(out.read_bytes())
        pool = descriptor_pool.DescriptorPool()
        pool.Add(desc.file[0])

        def lookup(name):
            d = pool.FindMessageTypeByName("pillarjet." + name)
            if hasattr(message_factory, "GetMessageClass"):
                return message_factory.GetMessageClass(d)
            return message_factory.MessageFactory(pool).GetPrototype(d)

        return lookup("Frame"), lookup("Matrix")


def project(frame, matrix):
    def decode(buf):
        mat = matrix.FromString(zlib.decompress(buf))
        return np.asarray(mat.data, "f4").reshape(tuple(mat.shape.dims))

    lasers = {l.name: l.first for l in frame.lasers}
    clouds = []
    for cal in sorted(frame.context.sensors, key=lambda c: c.name):
        image = lasers[cal.name]
        ri = decode(image.ranges)
        h, w = ri.shape[:2]
        ext = np.reshape(cal.extrinsic.transform, (4, 4))
        inc = (
            np.array(cal.beams)
            if cal.beams
            else cal.low + (np.arange(h) + 0.5) / h * (cal.high - cal.low)
        )
        i, j = np.where(ri[:, :, 0] > 0)
        theta = (1 - 2 * (j + 0.5) / w) * np.pi - np.arctan2(ext[1, 0], ext[0, 0])
        pitch = inc[::-1][i]
        xyz = ri[i, j, 0, None] * np.column_stack(
            (
                np.cos(theta) * np.cos(pitch),
                np.sin(theta) * np.cos(pitch),
                np.sin(pitch),
            )
        )
        xyz = xyz @ ext[:3, :3].T + ext[:3, 3]
        if image.poses:
            roll, pitch, yaw, tx, ty, tz = decode(image.poses)[i, j].T
            x, y, z = xyz.T
            y, z = (
                y * np.cos(roll) - z * np.sin(roll),
                y * np.sin(roll) + z * np.cos(roll),
            )
            x, z = (
                x * np.cos(pitch) + z * np.sin(pitch),
                z * np.cos(pitch) - x * np.sin(pitch),
            )
            world = np.column_stack(
                (
                    x * np.cos(yaw) - y * np.sin(yaw) + tx,
                    x * np.sin(yaw) + y * np.cos(yaw) + ty,
                    z + tz,
                )
            )
            pose = np.reshape(frame.pose.transform, (4, 4))
            xyz = (world - pose[:3, 3]) @ pose[:3, :3]
        clouds.append(np.column_stack((xyz, ri[i, j, 1])))
    return np.vstack(clouds).astype("<f4")


def waymo(source, dest):
    Frame, Matrix = schema()
    dest.mkdir(parents=True, exist_ok=True)
    with source.open("rb") as f:
        i = 0
        while True:
            header = f.read(12)
            if not header:
                break
            size, _ = struct.unpack("<QI", header)
            if size > 64000000:
                raise ValueError("Oversized frame")
            frame = Frame.FromString(f.read(size))
            if len(f.read(4)) != 4:
                raise EOFError("Truncated record")
            project(frame, Matrix).tofile(dest / f"{i:04}.bin")
            print(frame.context.name, i, frame.stamp, flush=True)
            i += 1
