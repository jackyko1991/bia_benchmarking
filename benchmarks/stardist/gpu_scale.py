"""
StarDist GPU-count scaling benchmark.

StarDist's TF/Keras backend doesn't natively support DDP.
We simulate multi-GPU throughput by running one model instance per GPU
in separate processes (via torchrun) and summing throughput.

Usage:
  torchrun --nproc_per_node=2 benchmarks/stardist/gpu_scale.py \
    --hardware gh200 --n-gpus 2 --batch-size 32 \
    --output-csv results/gh200/stardist/gpu_scale.csv
"""

import argparse
import logging
import os
import sys
import time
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
    peak_memory_gb,
    reset_peak_memory,
    sync,
)

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
log = logging.getLogger(__name__)

MODEL_NAME = "stardist"
IMG_SHAPE = (256, 256)


def make_batch(n: int, rng: np.random.Generator) -> list:
    imgs = []
    for _ in range(n):
        img = np.random.default_rng().poisson(10.0, IMG_SHAPE).astype(np.float32)
        img = img / (img.max() + 1e-8)
        imgs.append(img)
    return imgs


def run(args):
    from stardist.models import StarDist2D

    local_rank = int(os.environ.get("LOCAL_RANK", 0))
    world_size = int(os.environ.get("WORLD_SIZE", 1))

    # Point TF / stardist to the correct GPU
    os.environ["CUDA_VISIBLE_DEVICES"] = str(local_rank)

    if world_size > 1:
        torch.cuda.set_device(local_rank)
        dist.init_process_group(backend="gloo")  # gloo for non-torch model sync

    model = StarDist2D.from_pretrained("2D_versatile_fluo")
    rng = np.random.default_rng(local_rank)
    per_rank = max(1, args.batch_size // world_size)
    imgs = make_batch(per_rank, rng)

    for _ in range(args.warmup_iters):
        for img in imgs[:2]:
            model.predict_instances(img, prob_thresh=0.4)

    if world_size > 1:
        dist.barrier()

    sync()
    reset_peak_memory()
    t0 = time.perf_counter()

    for _ in range(args.n_iters):
        for img in imgs:
            model.predict_instances(img, prob_thresh=0.4)

    sync()
    elapsed = time.perf_counter() - t0
    mem = peak_memory_gb()

    if world_size > 1:
        dist.barrier()

    if local_rank == 0:
        throughput = per_rank * world_size * args.n_iters / elapsed
        gpu_info = get_gpu_info()
        log.info(f"n_gpus={world_size}  batch={args.batch_size}: {throughput:.1f} img/s")
        record = BenchmarkRecord(
            model=MODEL_NAME, hardware=args.hardware, mode="infer",
            batch_size=args.batch_size, n_gpus=world_size,
            throughput_img_per_sec=round(throughput, 3),
            wall_time_s=round(elapsed, 4),
            peak_gpu_mem_gb=round(mem, 4),
            img_shape=f"{IMG_SHAPE[0]}x{IMG_SHAPE[1]}",
            status="ok", **gpu_info,
        )
        append_csv([record], Path(args.output_csv))

    if world_size > 1:
        dist.destroy_process_group()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--hardware", default="unknown")
    parser.add_argument("--n-gpus", type=int, default=1)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--n-iters", type=int, default=10)
    parser.add_argument("--warmup-iters", type=int, default=3)
    parser.add_argument("--output-csv", required=True)
    args = parser.parse_args()
    run(args)


if __name__ == "__main__":
    main()
