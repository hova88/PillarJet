"""Train from scratch, fine-tune a native bundle, or resume a trusted checkpoint."""

import argparse
import copy
import json
import math
import os
import random
import time
from contextlib import nullcontext
from pathlib import Path

import numpy as np
import torch
from torch import distributed as dist
from torch.utils.data import DataLoader, DistributedSampler

from .data import Frames, collate
from .network import PillarJet
from .weights import initialize


def loss(outputs, heat, target):
    logits, *reg = outputs
    # Gaussian focal loss in logit space keeps hard examples finite under AMP.
    p = logits.sigmoid()
    pos = heat.eq(1)
    total = pos.sum().clamp_min(1)
    focal = torch.where(
        pos,
        (1 - p).square() * torch.nn.functional.softplus(-logits),
        (1 - heat).pow(4) * p.square() * torch.nn.functional.softplus(logits),
    )
    diff = (torch.cat(reg, 1) - target).abs() * pos.any(1, keepdim=True)
    return (focal.sum() + 0.25 * diff.sum()) / total


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("data", type=Path)
    parser.add_argument("--out", type=Path, default=Path("runs/train"))
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--init", type=Path)
    group.add_argument("--resume", type=Path)
    parser.add_argument("--epochs", default=30, type=int)
    parser.add_argument("--batch", default=4, type=int)
    parser.add_argument("--workers", default=4, type=int)
    parser.add_argument("--lr", default=0.001, type=float)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--fp32", action="store_true")
    parser.add_argument("--freeze-body", action="store_true")
    parser.add_argument(
        "--precision", choices=["auto", "fp16", "bf16", "fp32"], default="auto"
    )
    parser.add_argument("--accumulate", type=int, default=1)
    parser.add_argument("--ema", type=float, default=0.999)
    parser.add_argument(
        "--compile", action="store_true", help="Compile only the dense network"
    )
    parser.add_argument("--numpy", action="store_true", help="Reference NumPy packer")
    parser.add_argument("--prefetch", type=int, default=2)
    parser.add_argument("--log-every", type=int, default=20)
    args = parser.parse_args()
    if (
        min(args.epochs, args.batch, args.accumulate, args.log_every, args.prefetch) < 1
        or args.workers < 0
        or not 0 <= args.ema < 1
        or not 0 < args.lr < 1
    ):
        parser.error("Invalid training options")
    world = int(os.getenv("WORLD_SIZE", "1"))
    local = int(os.getenv("LOCAL_RANK", "0"))
    cuda = torch.cuda.is_available()
    if cuda:
        torch.cuda.set_device(local)
        torch.backends.cudnn.benchmark = True
        torch.backends.cuda.matmul.allow_tf32 = True
    device = torch.device("cuda", local) if cuda else torch.device("cpu")
    if world > 1:
        dist.init_process_group("nccl" if cuda else "gloo")
    rank = dist.get_rank() if world > 1 else 0
    seed = args.seed + rank
    torch.manual_seed(seed)
    np.random.seed(seed)
    random.seed(seed)
    precision = "fp32" if args.fp32 or not cuda else args.precision
    if precision == "auto":
        precision = "bf16" if torch.cuda.is_bf16_supported() else "fp16"
    if precision == "bf16" and not torch.cuda.is_bf16_supported():
        parser.error("BF16 unavailable")
    if not args.numpy:
        from .packing import build

        build()
    train = Frames(args.data / "train.jsonl", True, not args.numpy)
    val = Frames(args.data / "val.jsonl", False, not args.numpy)
    if set(x["points"] for x in train.rows) & set(x["points"] for x in val.rows):
        raise ValueError("Training/validation overlap")
    sampler = DistributedSampler(train, seed=args.seed) if world > 1 else None
    opts = dict(
        batch_size=args.batch,
        collate_fn=collate,
        pin_memory=cuda,
        num_workers=args.workers,
        persistent_workers=args.workers > 0,
    )
    if args.workers:
        opts["prefetch_factor"] = args.prefetch
    batches = DataLoader(train, sampler=sampler, shuffle=sampler is None, **opts)
    validation = DataLoader(val, shuffle=False, **opts) if rank == 0 else None
    model = PillarJet()
    if args.init:
        initialize(model, args.init)
    if args.freeze_body:
        model.requires_grad_(False)
        model.head.requires_grad_(True)
    model.to(device, memory_format=torch.channels_last)
    if world > 1 and cuda:
        model = torch.nn.SyncBatchNorm.convert_sync_batchnorm(model)
    if world > 1:
        train_model = torch.nn.parallel.DistributedDataParallel(
            model, device_ids=[local] if cuda else None, gradient_as_bucket_view=True
        )
    else:
        train_model = model
    ema = (
        copy.deepcopy(model).eval().requires_grad_(False)
        if args.ema and rank == 0
        else None
    )
    if args.compile:
        model.dense = torch.compile(model.dense, dynamic=False)
    params = [p for p in model.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(
        params, lr=args.lr, weight_decay=0.01, **({"fused": True} if cuda else {})
    )
    scaler = torch.cuda.amp.GradScaler(enabled=precision == "fp16")
    first, best, updates = 0, float("inf"), 0
    args.out.mkdir(exist_ok=True, parents=True)
    if args.resume:
        state = torch.load(args.resume, map_location="cpu", weights_only=True)
        model.load_state_dict(state["model"])
        if ema is not None:
            ema.load_state_dict(state.get("ema") or state["model"])
        opt.load_state_dict(state["optimizer"])
        if scaler.is_enabled() and state["scaler"]:
            scaler.load_state_dict(state["scaler"])
        first, best = state["epoch"] + 1, state["best"]
        updates = state.get("updates", 0)
        del state
    if first >= args.epochs:
        parser.error("Increase --epochs beyond the saved epoch")
    if not rank:
        config = {
            **vars(args),
            "device": str(device),
            "effective_precision": precision,
            "world": world,
            "frames": len(train),
            "val_frames": len(val),
        }
        (args.out / "config.json").write_text(json.dumps(config, default=str, indent=2))

    def forward(net, batch):
        f, idx, cells, heat, reg = (a.to(device, non_blocking=True) for a in batch)
        with torch.cuda.amp.autocast(
            enabled=precision != "fp32",
            dtype=torch.bfloat16 if precision == "bf16" else torch.float16,
        ):
            output = net(f, idx, cells, len(heat))
        return loss(output, heat, reg)

    def save(name, state):
        tmp = args.out / "checkpoint.tmp"
        torch.save(state, tmp)
        tmp.replace(args.out / (name + ".pt"))

    for epoch in range(first, args.epochs):
        start = time.perf_counter()
        if sampler:
            sampler.set_epoch(epoch)
        train_model.train()
        train_loss = torch.zeros((), device=device)
        opt.zero_grad(set_to_none=True)
        seen = 0
        for step, batch in enumerate(batches):
            if step % args.accumulate == 0:
                group_size = min(args.accumulate, len(batches) - step)
                progress = (epoch + step / len(batches)) / args.epochs
                factor = min(1.0, 0.1 + progress * 20) * (
                    0.05 + 0.95 * math.cos(progress * math.pi / 2) ** 2
                )
                lr = args.lr * factor
                for group in opt.param_groups:
                    group["lr"] = lr
            boundary = (step + 1) % args.accumulate == 0 or step + 1 == len(batches)
            with train_model.no_sync() if world > 1 and not boundary else nullcontext():
                value = forward(train_model, batch)
                scaler.scale(value / group_size).backward()
            train_loss += value.detach()
            seen += len(batch[3])
            if boundary:
                scaler.unscale_(opt)
                torch.nn.utils.clip_grad_norm_(params, 10.0)
                scaler.step(opt)
                scaler.update()
                opt.zero_grad(set_to_none=True)
                updates += 1
                if ema is not None:
                    decay = min(args.ema, (1 + updates) / (10 + updates))
                    with torch.no_grad():
                        torch._foreach_mul_(list(ema.parameters()), decay)
                        torch._foreach_add_(
                            list(ema.parameters()),
                            [p.detach() for p in model.parameters()],
                            alpha=1 - decay,
                        )
                        for a, b in zip(ema.buffers(), model.buffers()):
                            a.copy_(b)
            if not rank and (
                (step + 1) % args.log_every == 0 or step + 1 == len(batches)
            ):
                part = dict(
                    epoch=epoch + 1,
                    step=step + 1,
                    steps=len(batches),
                    loss=float(train_loss) / (step + 1),
                    lr=lr,
                    scans_s=seen * world / (time.perf_counter() - start),
                )
                with (args.out / "steps.jsonl").open("a") as log:
                    print(json.dumps(part, allow_nan=False), file=log)
        if world > 1:
            dist.all_reduce(train_loss)
        if not rank:
            train_mean = float(train_loss) / (world * len(batches))
            train_seconds = time.perf_counter() - start
            eval_net = ema if ema is not None else model.eval()
            with torch.no_grad():
                vl = float(
                    sum(forward(eval_net, b) for b in validation) / len(validation)
                )
            record = dict(
                epoch=epoch + 1,
                train=train_mean,
                validation=vl,
                seconds=time.perf_counter() - start,
                scans_s=seen * world / train_seconds,
                lr=lr,
            )
            line = json.dumps(record, allow_nan=False)
            new = vl < best
            best = min(best, vl)
            state = dict(
                model=model.state_dict(),
                ema=ema.state_dict() if ema is not None else None,
                optimizer=opt.state_dict(),
                scaler=scaler.state_dict(),
                epoch=epoch,
                best=best,
                updates=updates,
            )
            save("last", state)
            if new:
                save("best", state)
            with (args.out / "metrics.jsonl").open("a") as log:
                print(line, file=log)
            print(line, flush=True)
        if world > 1:
            dist.barrier()
    if world > 1:
        dist.destroy_process_group()


if __name__ == "__main__":
    main()
