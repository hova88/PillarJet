"""Single merged cloud ROS 1 bridge. All outputs retain the sensor timestamp."""

import json
import math

import numpy as np

from . import CLASSES
from .runtime import ROOT, Detector


def unpack(m):
    fields = {f.name: f for f in m.fields}
    p = np.zeros((m.height, m.width, 4), np.float32)
    if m.row_step < m.width * m.point_step or len(m.data) < m.height * m.row_step:
        raise ValueError("Short point buffer")
    for i, name in enumerate(["x", "y", "z"]):
        f = fields[name]
        if f.datatype != 7 or f.count != 1 or f.offset + 4 > m.point_step:
            raise ValueError("Expected float32 xyz")
        p[:, :, i] = np.ndarray(
            (m.height, m.width),
            ">f4" if m.is_bigendian else "<f4",
            buffer=m.data,
            offset=f.offset,
            strides=(m.row_step, m.point_step),
        )
    return p.reshape(-1, 4)


def main():
    import rospy as r
    from geometry_msgs.msg import Point
    from sensor_msgs.msg import PointCloud2
    from std_msgs.msg import String
    from visualization_msgs.msg import Marker, MarkerArray

    r.init_node("pillarjet")
    detector = Detector(r.get_param("~model", str(ROOT / "model")))
    score = r.get_param("~score", 0.35)
    offset = None if r.get_param("~auto_height", True) else r.get_param("~offset", 0.2)
    pub = r.Publisher("~markers", MarkerArray, queue_size=1)
    raw = r.Publisher("~detections", String, queue_size=1)

    def callback(m):
        try:
            boxes, dz = detector(unpack(m), m.header.stamp.to_sec(), offset, score)
        except (ValueError, RuntimeError, KeyError) as exc:
            r.logerr_throttle(1.0, str(exc))
            return
        raw.publish(
            json.dumps(
                dict(
                    frame_id=m.header.frame_id,
                    stamp_ns=m.header.stamp.to_nsec(),
                    dz=dz,
                    boxes=boxes.tolist(),
                )
            )
        )
        arr = MarkerArray()
        clear = Marker(header=m.header, action=Marker.DELETEALL)
        arr.markers.append(clear)
        for i, (x, y, z, l, w, h, a, s, k) in enumerate(boxes):
            line = Marker(
                header=m.header, ns=CLASSES[int(k)], id=i, type=Marker.LINE_LIST
            )
            line.pose.position = Point(x, y, z)
            line.pose.orientation.z = math.sin(a / 2)
            line.pose.orientation.w = math.cos(a / 2)
            line.color.r = 0.2
            line.color.g = 1.0
            line.color.b = 0.72
            line.color.a = 1.0
            line.scale.x = 0.05
            line.lifetime = r.Duration(0.25)
            corners = [
                Point(l * dx, w * dy, h * dz0)
                for dx in (-0.5, 0.5)
                for dy in (-0.5, 0.5)
                for dz0 in (-0.5, 0.5)
            ]
            for j in range(8):
                for bit in [1, 2, 4]:
                    if not j & bit:
                        line.points.extend([corners[j], corners[j | bit]])
            arr.markers.append(line)
        pub.publish(arr)

    r.Subscriber("~points", PointCloud2, callback, queue_size=1, buff_size=33554432)
    r.spin()


if __name__ == "__main__":
    main()
