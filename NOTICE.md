# Attribution and scope

PillarJet source is distributed under the [MIT license](LICENSE). Files derived from [NVIDIA CUDA-CenterPoint](https://github.com/NVIDIA-AI-IOT/CUDA-CenterPoint) in the compatibility path retain their NVIDIA copyright and MIT notices. The ROS entry point retains its original author attribution.

The separate [model bundle](https://huggingface.co/hova88/PillarJet) is a modified distribution of [Autoware Foundation CenterPoint Short Range](https://huggingface.co/AutowareFoundation/lidar_centerpoint) under Apache-2.0. Changes include folding, packing, cropping, graph splitting and removing the velocity branch. See its upstream notice and dataset caveats. No dataset access or training-data rights are granted here. Third-party SDKs, datasets and legacy weights have separate terms and are not bundled.

The figures show anonymized predictions. They contain no sensor logs, calibration files or ground-truth labels. This project is intended for research and offline evaluation. It has no vehicle safety certification.

## References

- [CenterPoint](https://arxiv.org/abs/2006.11275), Yin, Zhou and Krahenbuhl
- [PointPillars](https://arxiv.org/abs/1812.05784), Lang et al.
- [ConvNeXt](https://arxiv.org/abs/2201.03545), Liu et al.
