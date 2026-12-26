![PillarJet — CenterPoint for Jetson Orin](docs/assets/hero.png)

<p align="center">
<a href="https://huggingface.co/hova88/PillarJet"><b>Pretrained weights</b></a> &nbsp; · &nbsp;
<a href="docs/orin.md">Orin quickstart</a> &nbsp; · &nbsp;
<a href="docs/training.md">Training</a> &nbsp; · &nbsp;
<a href="docs/data.md">Datasets</a> &nbsp; · &nbsp;
<a href="docs/ros.md">ROS 1</a> &nbsp; · &nbsp;
<a href="docs/results.md">Benchmarks</a>
</p>

**Train a 3D LiDAR detector in PyTorch and run it on Jetson Orin Nano.** The same five-class network powers the standalone viewer and the ROS bridge.

| Median latency | P95 latency | Model | Input |
| :---: | :---: | :---: | :---: |
| **49.4 ms** | **58.4 ms** | **3.40 M** parameters | **1** LiDAR sweep |

[481 recorded scans](docs/results.md) · detector only · FP16 · Orin Nano

<table>
<tr><td width="50%"><img src="docs/assets/junction.gif" alt="Short-range detections in scene B"></td><td width="50%"><img src="docs/assets/street.gif" alt="Short-range detections in scene C"></td></tr>
<tr><td align="center">Scene B · 20 seconds</td><td align="center">Scene C · 19.9 seconds</td></tr>
</table>

**On JetPack 5** with [development packages](docs/orin.md) installed

```bash
git clone https://github.com/hova88/PillarJet.git
cd PillarJet
./deploy.sh
python3 -m pillarjet.view build/sample --loop
```

| | Highlights |
|---|---|
| **Train** | [nuScenes, Waymo and custom data](docs/data.md) · AMP · DDP · resumable fine-tuning |
| **Deploy** | [Tensor Core pillars, cuBLASLt ConvNeXt, TensorRT head](docs/architecture.md) · automatic ground alignment |
| **Inspect** | [NumPy API, live BEV, JSONL and PNG](docs/orin.md) · [ROS 1 and four-sensor compatibility](docs/ros.md) |

The demo generates synthetic scans. The figures show real predictions without ground truth. The [Autoware-derived model](https://huggingface.co/hova88/PillarJet) is intended for research. [Attribution and limitations](NOTICE.md) · [Contributing](CONTRIBUTING.md)
