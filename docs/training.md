# Train and export

Use a Linux training workstation with enough GPU memory for the chosen batch. Save the Jetson for target inference. Run all commands from the repository root. The trainer uses plain PyTorch. The label inspector with --save also needs OpenCV.

## First checkpoint

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements-train.txt
python -c 'import torch; print(torch.__version__, torch.cuda.is_available())'
python -m tools.clips nuscenes
python -m unittest discover -s tests -v
python -m pillarjet.train data/demo/nuscenes --epochs 1 --batch 1 --workers 0 --out runs/check
python -m pillarjet.weights runs/check/best.pt runs/export
```

The mini split is a pipeline check. For a quick CPU test, take one row from each manifest in a separate dataset with adjusted paths. For real experiments follow [the dataset guide](data.md) and use independent splits. Install a CUDA-enabled PyTorch wheel appropriate to your workstation. Start with batch size one if memory is limited.

## Fine-tune

Download the original deployment bundle on the workstation. Engine construction is unnecessary for training.

```bash
hf download hova88/PillarJet --revision bd8ac0427853d5ea1a69671399df1402e95373f4 --local-dir model
(cd model && sha256sum -c ../configs/model.sha256)
python -m pillarjet.train data/site --init model --batch 4 --epochs 20 --lr 0.0001 --out runs/site
```

The initializer reads folded PFN weights, expands the packed backbone to float32 and restores the upstream head including batch normalization statistics. Use --init only with the original Hub bundle. Use --resume for your own trainer checkpoints. Omit --init for random initialization. To train only the pyramid and prediction layers with a pretrained backbone, add --freeze-body.

## Scale up

```bash
torchrun --standalone --nproc_per_node=4 -m pillarjet.train data/nusc \
  --batch 4 --workers 4 --epochs 40 --lr 0.001 --out runs/nusc
```

Batch size and workers are per process. The command above has effective batch size 16. CUDA uses mixed precision, gradient scaling, pinned transfers and channels-last convolutions. Multiple GPUs use distributed sampling and synchronized batch normalization. Rank zero validates and writes checkpoints. Try --fp32 when isolating numerical issues. Increase workers while monitoring disk and host memory. Each worker packs variable-length arrays on the CPU. There is no dense 32-point padding on the training GPU.

The example learning rates are starting points. Augmentation includes lateral reflection, yaw jitter and joint scene scaling. AdamW uses 0.01 weight decay, a short warm-up and cosine decay. The objective combines Gaussian focal heatmap loss and positive-center L1 regression with weight 0.25. Validation loss chooses best.pt. Check per-class behavior and missed objects separately.

## Continue and deploy

```bash
python -m pillarjet.train data/site --resume runs/site/last.pt --out runs/site \
  --batch 4 --epochs 30 --lr 0.0001
python -m pillarjet.weights runs/site/best.pt runs/site/export
```

Epochs specifies the total target. Resume restores parameters, optimizer, epoch, EMA, update count, best loss and AMP state. Keep the precision, freezing and optimizer settings consistent. Changing the total length changes the schedule. Sampling and augmentation RNG state are not restored. Check metrics.jsonl for losses and epoch duration. Do not share an output directory between experiments.

Copy the four exported files as one directory to the Jetson and run from its checkout.

```bash
./deploy.sh runs/site/export
python3 -m pillarjet.view data/site/scans --model runs/site/export --loop
python3 -m pillarjet.evaluate data/site/val.jsonl --model runs/site/export --radius 1 --score .35
```

Evaluation uses the manifest dz for both labels and points. Predictions match the nearest unmatched same-class center in descending score order within a horizontal radius in metres. A null metric has an empty denominator. This diagnostic ignores heading and box overlap. Use the official dataset evaluators for leaderboard comparisons. Inspect score distributions, precision, recall and latency across conditions before tuning a cutoff.

## Performance settings

The native training packer builds with a C++14 compiler on first run. It uses a fixed counting grid, stable per-cell ordering and one representative for padded lanes. It does not change the model shapes or require CUDA extensions in training. Use --numpy for a reference run. The loader can prefetch multiple batches into pinned memory.

```bash
torchrun --standalone --nproc_per_node=4 -m pillarjet.train data/site \
  --init model --epochs 30 --batch 4 --accumulate 2 --lr 0.0001 \
  --precision auto --workers 4 --prefetch 3 --compile --out runs/scale
```

| Option | Behavior |
|---|---|
| --precision auto | BF16 where supported, FP16 with loss scaling on other CUDA devices, FP32 on CPU |
| --compile | Use torch.compile on the fixed-grid dense stages only. Variable-length point packing stays eager. Compare after warm-up because compilation can dominate short runs |
| --accumulate 2 | Two microbatches per update. DDP defers gradient synchronization to the final microbatch. A partial final group is flushed |
| --ema 0.999 | Update an exponential average after optimizer steps. Validation and export select this average. Zero disables it |
| --prefetch 3 | Queue three batches per loader worker. Set workers to zero when diagnosing loading errors |
| --log-every 20 | Record step metrics every 20 batches, plus the last one of each epoch |

The example has an effective batch size of 32. Increasing it changes optimization dynamics. CUDA uses fused AdamW, cuDNN algorithm selection and TF32-enabled matrix multiplication. Use --fp32 to disable autocast. TF32 may still be active. No universal throughput optimum is assumed. Compare validation metrics, elapsed time, GPU utilization and memory on the intended workstation. Time a steady-state epoch after compilation and cache warm-up. See [Train Studio](studio.md) to launch jobs without a shell.
