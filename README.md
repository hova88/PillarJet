![PillarJet — CenterPoint for Jetson Orin](docs/assets/hero.png)

<p align="center">
<a href="https://huggingface.co/hova88/PillarJet"><b>Weights</b></a> &nbsp; · &nbsp;
<a href="docs/clips.md">Demo clips</a> &nbsp; · &nbsp;
<a href="docs/studio.md">Train Studio</a> &nbsp; · &nbsp;
<a href="docs/training.md">Training</a> &nbsp; · &nbsp;
<a href="docs/orin.md">Orin</a> &nbsp; · &nbsp;
<a href="docs/ros.md">ROS 1</a> &nbsp; · &nbsp;
<a href="docs/results.md">Results</a>
</p>

**One short-range LiDAR network from PyTorch training to Jetson deployment.**

| Orin Nano median | P95 | Trainable parameters | CPU pillar packing |
| :---: | :---: | :---: | :---: |
| **38.6 ms** | **48.3 ms** | **3.40 M** | **6.8×** vs NumPy |

[404 nuScenes mini keyframes](docs/results.md) · FP16 detector only · packing measured separately on 81 frames

<table>
<tr><td width="50%"><img src="docs/assets/scene-0916.gif" alt="Parked vehicles and pedestrians"></td><td width="50%"><img src="docs/assets/scene-1094.gif" alt="Night traffic after rain"></td></tr>
<tr><td align="center">nuScenes 0916 · Parking lot</td><td align="center">nuScenes 1094 · Night after rain</td></tr>
</table>

### Run on Orin

[JetPack 5 prerequisites](docs/orin.md) · [Waymo tutorial frames & nuScenes sequences](docs/clips.md)

```bash
git clone https://github.com/hova88/PillarJet.git
cd PillarJet
./deploy.sh
python3 -m pillarjet.view data/demo/waymo --hz 0.5 --loop
```

### Train Studio

[Launch experiments](docs/studio.md) · [Prepare custom scans](docs/data.md) · [Scale training](docs/training.md) · [Export for Orin](docs/architecture.md)

![Train Studio with a two-epoch nuScenes pipeline check](docs/assets/studio.png)

```bash
pip install -r requirements-train.txt
python -m tools.clips nuscenes
python -m pillarjet.studio
```

Open [Train Studio](http://127.0.0.1:8765). Use a CUDA workstation for training. The preview uses a tiny CPU test run.

**Research use** · [Autoware-derived model](https://huggingface.co/hova88/PillarJet) · [nuScenes / Motional imagery, CC BY-NC-SA 4.0](NOTICE.md) · [Contributing](CONTRIBUTING.md)
