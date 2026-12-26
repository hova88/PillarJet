"""Train from scratch, fine-tune a native bundle, or resume a trusted checkpoint."""

import argparse
import json
import os
import random
import time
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
    args = parser.parse_args()
    world = int(os.getenv("WORLD_SIZE", "1"))
    local = int(os.getenv("LOCAL_RANK", "0"))
    cuda = torch.cuda.is_available()
    if cuda:
        torch.cuda.set_device(local)
    device = torch.device("cuda", local) if cuda else torch.device("cpu")
    if world > 1:
        dist.init_process_group("nccl" if cuda else "gloo")
    rank = dist.get_rank() if world > 1 else 0
    seed = args.seed + rank
    torch.manual_seed(seed)
    np.random.seed(seed)
    random.seed(seed)
    model = PillarJet()
    if args.init:
        initialize(model, args.init)
    if args.freeze_body:
        model.requires_grad_(False)
        model.head.requires_grad_(True)
    model.to(device, memory_format=torch.channels_last)
    if world > 1:
        if cuda:
            model = torch.nn.SyncBatchNorm.convert_sync_batchnorm(model)
        train_model = torch.nn.parallel.DistributedDataParallel(
            model, device_ids=[local] if cuda else None
        )
    else:
        train_model = model
    train = Frames(args.data / "train.jsonl", True)
    val = Frames(args.data / "val.jsonl")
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
    batches = DataLoader(train, sampler=sampler, shuffle=sampler is None, **opts)
    validation = DataLoader(val, shuffle=False, **opts) if rank == 0 else None
    opt = torch.optim.AdamW(
        (p for p in model.parameters() if p.requires_grad),
        lr=args.lr,
        weight_decay=0.01,
    )
    amp = cuda and not args.fp32
    scaler = torch.cuda.amp.GradScaler(enabled=amp)
    first, best = 0, float("inf")
    args.out.mkdir(exist_ok=True, parents=True)
    if args.resume:
        state = torch.load(args.resume, map_location="cpu", weights_only=True)
        model.load_state_dict(state["model"])
        opt.load_state_dict(state["optimizer"])
        scaler.load_state_dict(state["scaler"])
        first, best = state["epoch"] + 1, state["best"]
        del state
    if first >= args.epochs:
        parser.error("Increase --epochs beyond the saved epoch")

    def forward(net, batch):
        f, idx, cells, heat, reg = (a.to(device, non_blocking=True) for a in batch)
        with torch.cuda.amp.autocast(enabled=amp):
            output = net(f, idx, cells, len(heat))
        return loss(output, heat, reg)

    for epoch in range(first, args.epochs):
        start = time.perf_counter()
        if sampler:
            sampler.set_epoch(epoch)
        train_model.train()
        train_loss = torch.zeros((), device=device)
        for step, batch in enumerate(batches):
            progress = (epoch + step / len(batches)) / args.epochs
            factor = min(1.0, 0.1 + progress * 20) * (
                0.05 + 0.95 * np.cos(progress * np.pi / 2) ** 2
            )
            for group in opt.param_groups:
                group["lr"] = float(args.lr * factor)
            opt.zero_grad(set_to_none=True)
            value = forward(train_model, batch)
            scaler.scale(value).backward()
            scaler.unscale_(opt)
            torch.nn.utils.clip_grad_norm_(train_model.parameters(), 10.0)
            scaler.step(opt)
            scaler.update()
            train_loss += value.detach()
        if world > 1:
            dist.all_reduce(train_loss)
        if not rank:
            model.eval()
            with torch.no_grad():
                vl = float(sum(forward(model, b) for b in validation) / len(validation))
            record = dict(
                epoch=epoch + 1,
                train=float(train_loss) / (world * len(batches)),
                validation=vl,
                seconds=time.perf_counter() - start,
            )
            line = json.dumps(record, allow_nan=False)
            print(line, flush=True)
            with (args.out / "metrics.jsonl").open("a") as log:
                print(line, file=log)
            new = vl < best
            best = min(best, vl)
            state = dict(
                model=model.state_dict(),
                optimizer=opt.state_dict(),
                scaler=scaler.state_dict(),
                epoch=epoch,
                best=best,
            )
            for name in ["best", "last"] if new else ["last"]:
                tmp = args.out / "checkpoint.tmp"
                torch.save(state, tmp)
                tmp.replace(args.out / (name + ".pt"))
        if world > 1:
            dist.barrier()
    if world > 1:
        dist.destroy_process_group()


if __name__ == "__main__":
    main()
