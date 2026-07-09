"""
Cellpose GPU-count scaling benchmark.

Runs inference with 1 and 2 GPUs (using DataParallel-style distribution).
For multi-GPU we split the batch across devices and measure combined throughput.

Usage:
  torchrun --nproc_per_node=2 benchmarks/cellpose/gpu_scale.py \
    --hardware gh200 --n-gpus 2 --batch-size 64 \
    --output-csv results/gh200/cellpose/gpu_scale.csv
"""

import argparse
import logging
import os
import sys
from pathlib import Path

import numpy as np
import torch
import torch.distributed as dist

sys.path.insert(0, str(Path(__file__).parents[2]))
from benchmarks.common.gpu_utils import (
    BenchmarkRecord,
    BenchmarkTimer,
    append_csv,
    get_gpu_info,
    make_oom_record,
)

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
log = logging.getLogger(__name__)

MODEL_NAME = "cellpose"
IMG_SHAPE = (512, 512)


def make_batch(batch_size: int, rng: np.random.Generator) -> list:
    imgs = []
    for _ in range(batch_size):
        img = rng.poisson(10.0, (*IMG_SHAPE, 3)).astype(np.float32)
        for _ in range(30):
            cy, cx = rng.integers(20, IMG_SHAPE[0] - 20), rng.integers(20, IMG_SHAPE[1] - 20)
            r = rng.integers(8, 20)
            yy, xx = np.ogrid[:IMG_SHAPE[0], :IMG_SHAPE[1]]
            mask = (yy - cy) ** 2 + (xx - cx) ** 2 < r ** 2
            img[mask, 0] += rng.uniform(80, 200)
        imgs.append(np.clip(img, 0, 255).astype(np.uint8))
    return imgs


def run_distributed(args):
    """Each rank gets a sub-batch; we measure aggregate throughput across all ranks."""
    from cellpose import models as cp_models

    local_rank = int(os.environ.get("LOCAL_RANK", 0))
    world_size = int(os.environ.get("WORLD_SIZE", 1))

    torch.cuda.set_device(local_rank)

    if world_size > 1:
        dist.init_process_group(backend="nccl")

    gpu_info = get_gpu_info()
    global_rank = dist.get_rank() if world_size > 1 else 0
    if global_rank == 0:
        log.info(f"GPU: {gpu_info['gpu_name']}  world_size={world_size}")

    model = cp_models.CellposeModel(gpu=True)
    rng = np.random.default_rng(local_rank)

    # Each rank processes batch_size / world_size images
    per_rank_bs = max(1, args.batch_size // world_size)
    imgs = make_batch(per_rank_bs, rng)

    # Warmup
    for _ in range(args.warmup_iters):
        model.eval(imgs, diameter=30, batch_size=per_rank_bs)

    if world_size > 1:
        dist.barrier()

    with BenchmarkTimer() as t:
        for _ in range(args.n_iters):
            model.eval(imgs, diameter=30, batch_size=per_rank_bs)

    if world_size > 1:
        dist.barrier()

    # Only rank 0 writes the CSV
    global_rank = dist.get_rank() if world_size > 1 else 0
    if global_rank == 0:
        total_imgs = per_rank_bs * world_size * args.n_iters
        throughput = total_imgs / t.elapsed
        log.info(
            f"n_gpus={world_size}  batch={args.batch_size}: "
            f"{throughput:.1f} img/s  mem={t.peak_mem_gb:.2f} GB"
        )
        record = BenchmarkRecord(
            model=MODEL_NAME,
            hardware=args.hardware,
            mode="infer",
            batch_size=args.batch_size,
            n_gpus=world_size,
            throughput_img_per_sec=round(throughput, 3),
            wall_time_s=round(t.elapsed, 4),
            peak_gpu_mem_gb=round(t.peak_mem_gb, 4),
            img_shape=f"{IMG_SHAPE[0]}x{IMG_SHAPE[1]}",
            status="ok",
            **gpu_info,
        )
        append_csv([record], Path(args.output_csv))

    if world_size > 1:
        dist.destroy_process_group()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--hardware", default="unknown")
    parser.add_argument("--mode", default="infer")
    parser.add_argument("--n-gpus", type=int, default=1)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--n-iters", type=int, default=10)
    parser.add_argument("--warmup-iters", type=int, default=3)
    parser.add_argument("--output-csv", required=True)
    args = parser.parse_args()

    run_distributed(args)


if __name__ == "__main__":
    main()
