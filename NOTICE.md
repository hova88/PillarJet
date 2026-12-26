# Attribution and scope

PillarJet source is distributed under the [MIT license](LICENSE). Files derived from [NVIDIA CUDA-CenterPoint](https://github.com/NVIDIA-AI-IOT/CUDA-CenterPoint) in the compatibility path retain their NVIDIA copyright and MIT notices. The ROS entry point retains its original author attribution.

The separate [model bundle](https://huggingface.co/hova88/PillarJet) is a modified distribution of [Autoware Foundation CenterPoint Short Range](https://huggingface.co/AutowareFoundation/lidar_centerpoint) under Apache-2.0. Changes include folding, packing, cropping, graph splitting and removing the velocity branch. See its upstream notice and dataset caveats. No dataset access or training-data rights are granted here. Third-party SDKs, datasets and legacy weights have separate terms and are not bundled.

The project is intended for research and offline evaluation. It has no vehicle safety certification.

## References

- [CenterPoint](https://arxiv.org/abs/2006.11275), Yin, Zhou and Krahenbuhl
- [PointPillars](https://arxiv.org/abs/1812.05784), Lang et al.
- [ConvNeXt](https://arxiv.org/abs/2201.03545), Liu et al.

## Demo media

The README banner, gallery, model-card images and Studio example contain transformed nuScenes mini data from nuScenes / Motional, including scenes 0916, 1094 and 0103. Changes include coordinate projection, rendering, annotation or model overlays and animation. These media are distributed separately under [CC BY-NC-SA 4.0](https://creativecommons.org/licenses/by-nc-sa/4.0/). See [nuScenes](https://www.nuscenes.org/nuscenes) and [terms of use](https://www.nuscenes.org/terms-of-use).

The local Waymo demonstration uses the Waymo Open Dataset provided by Waymo LLC. Its data is governed by the [Waymo Dataset License Agreement for Non-Commercial Use](https://waymo.com/open/terms/). The tutorial schema describes a subset of the published dataset wire format. The repository and Hub bundle exclude Waymo recordings and rendered Waymo clips.

```bibtex
@misc{waymo_open_dataset, title = {Waymo Open Dataset: An autonomous driving dataset}, website = {\url{https://www.waymo.com/open}}, year = {2019-2025} }
```
