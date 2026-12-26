# Network and coordinate contract

```mermaid
flowchart LR
    A[XYZI] --> B[Ground offset]
    B --> C[Stable pillars]
    C --> D[ConvNeXt]
    D --> E[72 x 72]
    D --> F[36 x 36]
    D --> G[18 x 18]
    E --> H[TensorRT head]
    F --> H
    G --> H
    H --> I[Decode and suppress]
    I --> J[NumPy or ROS]
```

| Stage | Invariant |
|---|---|
| Coordinates | x forward, y left, z up. Public rows are x, y, z, length, width, height, yaw, score, class index |
| Labels | 0 car, 1 truck, 2 bus, 3 bicycle, 4 pedestrian |
| Grid | 288 by 288 at 0.16 m. Lower corner (-15.36, -23.04), z in [-3, 5). Center shifted 7.68 m forward |
| Encoder | Stable first 32 points per pillar. XYZ, zero age, three mean offsets, three cell offsets. Two affine layers with ReLU and max pooling |
| Body | Block counts 3, 3, 2, 1, 1. Widths 32 then 192. Depthwise 7 by 7 kernels, layer normalization and two projections |
| Head | Three NHWC FP16 feature maps. NCHW heatmap, sub-cell offsets, height, log dimensions and angle features |
| Decode | 0.64 m stride, x in [-12,30], absolute y up to 20. One winning class per cell. Confidence floor 0.10 |

Ground estimation uses near-field samples, planar consensus and residual checks. It applies a vertical translation only. A robust temporal filter rejects isolated jumps. Before a valid estimate the fallback is +0.20 m. The standalone API subtracts the applied offset from output centers. Fixed vehicle masking is sensor-specific. Test its effect if mounting dimensions change. At over 64,000 occupied cells the encoder retries with the inner crop.

The internal wire format is log width, log length, log height and the negative cosine and sine of heading. Native decoding represents width along the first local axis. The public adapter restores length first and subtracts a quarter turn. The legacy ROS path intentionally retains its own marker convention. The training loss targets the same five wire outputs. Yaw wraps modulo two pi. A shared regression vector supports one center per cell.

## Reproduce the conversion

The primary bundle is a deployment conversion. No proprietary training schedule is assumed. Use a workstation with NumPy 1.23.5 and ONNX 1.14.1 for byte comparisons.

```bash
hf download AutowareFoundation/lidar_centerpoint --revision 494c8171def40bd36cc2feb323e0a5acbfab132b \
  short_range/pts_voxel_encoder.onnx short_range/pts_backbone_neck_head.onnx --local-dir runs/upstream
python tools/import_autoware.py runs/upstream/short_range
(cd runs/upstream/short_range && sha256sum -c ../../../configs/model.sha256)
```

This importer is graph-specific and checks both source hashes. TensorRT plans depend on the target device and library versions. Re-exporting a trained PyTorch head produces a different ONNX graph. Do not apply the original bundle checksum to custom exports.
