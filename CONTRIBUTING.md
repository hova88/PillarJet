# Contributing

Keep code, documentation, logs and public examples in English. Run the following commands from the repository root after installing requirements-train.txt.

```bash
python -m unittest discover -s tests -v
python -m tools.clips nuscenes
python -m pillarjet.inspect data/demo/nuscenes/train.jsonl
```

For deployment changes, include JetPack and TensorRT versions, the exact benchmark command, scan count, timing boundaries and latency percentiles. Compare geometry, class and score on the same inputs. For dataset adapters, include an axis and yaw example with synthetic labels. Keep raw sensor recordings, tokens, engines and dataset-specific files out of pull requests. Preserve upstream notices.
