"""
Cellpose batch-size scaling benchmark.

Measures inference throughput as batch size grows until OOM.
Uses synthetic fluorescence images (no internet needed on compute node).

Usage:
  python benchmarks/cellpose/batch_scale.py \
    --hardware gh200 --mode infer \
    --batch-sizes 1,2,4,8,16,32,64,128 \
    --output-csv results/gh200/cellpose/batch_scale_infer.csv
"""

import argparse
import logging
import sys
from pathlib import Path

import numpy as np
import torch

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
    """Generate a list of uint8 RGB images for cellpose.eval()."""
    imgs = []
    for _ in range(batch_size):
        img = rng.poisson(10.0, (*IMG_SHAPE, 3)).astype(np.float32)
        # add blobs
        for _ in range(30):
            cy, cx = rng.integers(20, IMG_SHAPE[0] - 20), rng.integers(20, IMG_SHAPE[1] - 20)
            r = rng.integers(8, 20)
            yy, xx = np.ogrid[:IMG_SHAPE[0], :IMG_SHAPE[1]]
            mask = (yy - cy) ** 2 + (xx - cx) ** 2 < r ** 2
            img[mask, 0] += rng.uniform(80, 200)
        imgs.append(np.clip(img, 0, 255).astype(np.uint8))
    return imgs


def benchmark_inference(args):
    from cellpose import models as cp_models

    gpu_info = get_gpu_info()
    log.info(f"GPU: {gpu_info['gpu_name']}  CUDA: {gpu_info['cuda_version']}  arch: {gpu_info['arch']}")

    log.info("Loading Cellpose cyto3 model …")
    model = cp_models.Cellpose(gpu=torch.cuda.is_available(), model_type="cyto3")

    rng = np.random.default_rng(0)
    records = []

    for bs in args.batch_sizes:
        imgs = make_batch(bs, rng)

        log.info(f"  batch_size={bs}: warmup …")
        try:
            for _ in range(args.warmup_iters):
                model.eval(imgs, diameter=30, channels=[0, 0], batch_size=bs)

            log.info(f"  batch_size={bs}: benchmarking ({args.n_iters} iters) …")
            with BenchmarkTimer() as t:
                for _ in range(args.n_iters):
                    model.eval(imgs, diameter=30, channels=[0, 0], batch_size=bs)

            throughput = bs * args.n_iters / t.elapsed
            log.info(
                f"  batch_size={bs}: {throughput:.1f} img/s  "
                f"mem={t.peak_mem_gb:.2f} GB  time={t.elapsed:.2f}s"
            )
            records.append(
                BenchmarkRecord(
                    model=MODEL_NAME,
                    hardware=args.hardware,
                    mode="infer",
                    batch_size=bs,
                    n_gpus=1,
                    throughput_img_per_sec=round(throughput, 3),
                    wall_time_s=round(t.elapsed, 4),
                    peak_gpu_mem_gb=round(t.peak_mem_gb, 4),
                    img_shape=f"{IMG_SHAPE[0]}x{IMG_SHAPE[1]}",
                    status="ok",
                    **gpu_info,
                )
            )
        except (torch.cuda.OutOfMemoryError, RuntimeError) as e:
            if "out of memory" in str(e).lower() or isinstance(e, torch.cuda.OutOfMemoryError):
                log.warning(f"  batch_size={bs}: OOM – stopping sweep.")
                records.append(
                    make_oom_record(
                        model=MODEL_NAME, hardware=args.hardware, mode="infer",
                        batch_size=bs, n_gpus=1,
                        img_shape=f"{IMG_SHAPE[0]}x{IMG_SHAPE[1]}", **gpu_info,
                    )
                )
                break
            raise

    if records:
        append_csv(records, Path(args.output_csv))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--hardware", default="unknown")
    parser.add_argument("--mode", default="infer", choices=["infer"])
    parser.add_argument("--batch-sizes", default="1,2,4,8,16,32,64,128,256",
                        type=lambda s: [int(x) for x in s.split(",")])
    parser.add_argument("--n-iters", type=int, default=10)
    parser.add_argument("--warmup-iters", type=int, default=3)
    parser.add_argument("--output-csv", required=True)
    args = parser.parse_args()

    benchmark_inference(args)


if __name__ == "__main__":
    main()
