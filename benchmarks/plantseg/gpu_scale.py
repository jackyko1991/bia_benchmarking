"""
PlantSeg 3D UNet GPU-count scaling benchmark (DDP).

Usage:
  torchrun --nproc_per_node=2 benchmarks/plantseg/gpu_scale.py \
    --hardware gh200 --mode train --batch-size 8 \
    --output-csv results/gh200/plantseg/gpu_scale_train.csv
"""

import argparse
import logging
import os
import sys
from pathlib import Path

import numpy as np
import torch
import torch.distributed as dist
from torch.nn.parallel import DistributedDataParallel as DDP
import torch.optim as optim

sys.path.insert(0, str(Path(__file__).parents[2]))
from benchmarks.common.gpu_utils import (
    BenchmarkRecord, BenchmarkTimer, append_csv, get_gpu_info,
)
from benchmarks.plantseg.unet3d import PlantSegUNet3D

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
log = logging.getLogger(__name__)

MODEL_NAME = "plantseg"
VOL_SHAPE = (64, 256, 256)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--hardware", default="unknown")
    parser.add_argument("--mode", default="train", choices=["train", "infer"])
    parser.add_argument("--n-gpus", type=int, default=1)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--n-iters", type=int, default=10)
    parser.add_argument("--warmup-iters", type=int, default=3)
    parser.add_argument("--output-csv", required=True)
    args = parser.parse_args()

    local_rank = int(os.environ.get("LOCAL_RANK", 0))
    world_size = int(os.environ.get("WORLD_SIZE", 1))

    torch.cuda.set_device(local_rank)
    device = torch.device(f"cuda:{local_rank}")

    if world_size > 1:
        dist.init_process_group(backend="nccl")

    gpu_info = get_gpu_info()
    global_rank = dist.get_rank() if world_size > 1 else 0
    if global_rank == 0:
        log.info(f"GPU: {gpu_info['gpu_name']}  world_size={world_size}")

    model = PlantSegUNet3D(features=(32, 64, 128, 256)).to(device)
    if world_size > 1:
        model = DDP(model, device_ids=[local_rank])

    optimizer = optim.Adam(model.parameters(), lr=1e-4)
    criterion = torch.nn.CrossEntropyLoss()

    per_rank_bs = max(1, args.batch_size // world_size)
    rng = np.random.default_rng(local_rank)

    def make_batch():
        vol = rng.poisson(10.0, (per_rank_bs, 1, *VOL_SHAPE)).astype(np.float32) / 255.0
        return torch.from_numpy(vol).to(device)

    target = torch.zeros(per_rank_bs, *VOL_SHAPE, dtype=torch.long, device=device)

    model.train() if args.mode == "train" else model.eval()

    for _ in range(args.warmup_iters):
        batch = make_batch()
        if args.mode == "train":
            optimizer.zero_grad()
            criterion(model(batch), target).backward()
            optimizer.step()
        else:
            with torch.no_grad():
                _ = model(batch)

    if world_size > 1:
        dist.barrier()

    with BenchmarkTimer() as t:
        for _ in range(args.n_iters):
            batch = make_batch()
            if args.mode == "train":
                optimizer.zero_grad()
                criterion(model(batch), target).backward()
                optimizer.step()
            else:
                with torch.no_grad():
                    _ = model(batch)

    if world_size > 1:
        dist.barrier()

    global_rank = dist.get_rank() if world_size > 1 else 0
    if global_rank == 0:
        throughput = per_rank_bs * world_size * args.n_iters / t.elapsed
        vol_str = "x".join(str(d) for d in VOL_SHAPE)
        log.info(f"n_gpus={world_size}  batch={args.batch_size}: {throughput:.2f} vol/s")
        record = BenchmarkRecord(
            model=MODEL_NAME, hardware=args.hardware, mode=args.mode,
            batch_size=args.batch_size, n_gpus=world_size,
            throughput_img_per_sec=round(throughput, 4),
            wall_time_s=round(t.elapsed, 4),
            peak_gpu_mem_gb=round(t.peak_mem_gb, 4),
            img_shape=vol_str,
            status="ok", **gpu_info,
        )
        append_csv([record], Path(args.output_csv))

    if world_size > 1:
        dist.destroy_process_group()


if __name__ == "__main__":
    main()
