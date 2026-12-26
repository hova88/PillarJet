# Train Studio

[Prepare custom scans](data.md) · [Scale training](training.md) · [Export for Orin](architecture.md)

![Train Studio during a two-epoch nuScenes CPU test](assets/studio.png)

Run from the checkout root in your training environment. No Node.js, hosted tracking service or external dashboard account is required.

```bash
pip install -r requirements-train.txt
python -m tools.clips nuscenes
python -m pillarjet.studio
```

Visit [127.0.0.1:8765](http://127.0.0.1:8765). Set --port to change the listener. The dashboard is a single-user process manager for trusted local datasets and checkpoints. Keep it on loopback. For a remote GPU host use SSH forwarding on the same port. Do not expose it through a public proxy.

## Run a training experiment

1. Select a folder under data containing train.jsonl and val.jsonl. Use **Next** to inspect validation label frames. These boxes have a display value of 1.00 because they are annotations. They do not measure detector confidence.
2. Pick a unique run name. Check **Initialize from model/** after downloading the [pretrained bundle](training.md). Clear this box for random initialization. For a lightweight fine-tune enable **Train neck and head only** with the bundle.
3. Set total epochs, learning rate, workers, per-process batch, gradient accumulation and process count. One process per GPU is typical. Auto precision selects BF16 on supported CUDA hardware, FP16 on other CUDA devices and FP32 on CPU. Dense compilation is optional.
4. Start training. The Studio refreshes every three seconds. Step data is logged every five batches and at epoch end. Curves update after validation. Multi-process step loss is from rank zero. The epoch loss averages all ranks. Validation uses the moving average when enabled.
5. Switch experiments with the run selector. **Stop** terminates the managed process group. Unfinished steps are lost. **Resume** loads last.pt with the saved run settings and uses the new total epoch count. It resumes at epoch boundaries. Keep the server running while a job is active. Closing the browser leaves the job running. Restarting the server does not recover process control.
6. **Export best** reads best.pt and writes the four portable model files under runs/RUN/export. This action refreshes that directory and invalidates its previous TensorRT plan. Transfer the folder to Orin and run `./deploy.sh runs/RUN/export`.

## Files

| Artifact | Contents |
|---|---|
| config.json | Resolved device, precision, dataset sizes and launch options |
| steps.jsonl | Training progress, running loss and scan throughput |
| metrics.jsonl | Epoch losses, learning rate, elapsed seconds, training scans per second |
| console.log | Studio job output and errors |
| last.pt / best.pt | Model, moving average, optimizer, gradient scaler and epoch state |
| export/ | PFN, plane samples, packed ConvNeXt weights and ONNX head |

Use only locally trusted inputs. A full nuScenes or Waymo training job needs much more compute than the dashboard smoke test. Keep training and real-time deployment on separate machines when benchmarking.
