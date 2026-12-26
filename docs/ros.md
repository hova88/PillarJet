# ROS 1 Noetic

## One merged cloud

Complete [deployment](orin.md), start roscore on an isolated test network and source Noetic in each terminal. Supply a cloud already expressed in a level vehicle frame. The bridge performs no TF transformation.

```bash
source /opt/ros/noetic/setup.bash
rosparam load configs/ros.yaml /pillarjet
python3 -m pillarjet.ros /pillarjet/points:=/lidar/points
```

| Topic | Type | Meaning |
|---|---|---|
| /pillarjet/points | sensor_msgs/PointCloud2 | float32 x, y, z fields. Row padding and byte order supported |
| /pillarjet/markers | visualization_msgs/MarkerArray | Clear followed by oriented line lists, 0.25 s lifetime |
| /pillarjet/detections | std_msgs/String | JSON with frame_id, stamp_ns, dz and boxes in [public order](architecture.md) |

Set RViz Fixed Frame to the input frame and add the cloud and MarkerArray. Private parameters are score, auto_height, offset and model. Offset applies when auto_height is false. Use an absolute directory for a custom model. Inputs use queue depth one. The bridge retains the sensor timestamp. Watch downstream timeouts independently, especially after malformed scans.

## Four-sensor vehicle adapter

The optional C++ adapter under compat preserves the original four-topic interface, marker convention and additional postprocessing. Its ten-class mode uses a separate sparse network. The public bundle contains only the five-class model. Supply a compatible [CUDA-CenterPoint](https://github.com/NVIDIA-AI-IOT/CUDA-CenterPoint) libspconv SDK with include/spconv and lib/aarch64/libspconv.so. For ten classes also supply the corresponding centerpoint.scn.onnx and rpn_centerhead_sim.onnx in model/. These optional binaries and weights are external.

```bash
source /opt/ros/noetic/setup.bash
cmake -S . -B build-ros -DVEHICLE=ON -DCMAKE_BUILD_TYPE=Release -DSPCONV=/absolute/path/to/libspconv
cmake --build build-ros --parallel 2
python3 compat/export_aux.py
rosparam load configs/vehicle.yaml /centerpoint
./build-ros/centerpoint_ros_node
```

The auxiliary exporter requires ONNX and TensorRT. For five-class vehicle testing skip that exporter and run the executable with `_keep_legacy_classes:=false`. The C++ executable still links the SDK. The vehicle configuration uses auto height, a +0.20 m legacy output offset, near car and truck scores of 0.35 and support mode 2. Send the four original float32 XYZI clouds with valid TF to rslidar. Test timestamp skew and stale-stream behavior before use.

| Direction | Default topics |
|---|---|
| Inputs | /rslidar_points_left, /rslidar_points_right, /rslidar_points_mid, /rslidar_points_front |
| Markers | /box and /box_wireframe |
| Diagnostics | /centerpoint/small_box_diagnostics |

Use `rviz -d configs/vehicle.rviz` and ordinary ROS remaps such as `rslidar_points_front:=/front/points`. Never run two nodes publishing the same output namespace. Mode-specific outputs differ in class IDs, marker scaling, timestamp semantics and filtering. Verify consumers with recorded data before integration.
