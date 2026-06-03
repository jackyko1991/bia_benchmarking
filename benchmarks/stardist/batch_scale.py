"""
StarDist batch-size scaling benchmark (inference).

Uses StarDist 2D model (2D_versatile_fluo) on synthetic fluorescence images.
Bypasses the high-level predict() API to control batching directly via the
underlying Keras/TF predict_on_batch or PyTorch forward pass.

Usage:
  python benchmarks/stardist/batch_scale.py \
    --hardware gh200 --mode infer \
    --batch-sizes 1,2,4,8,16,32,64,128 \
    --output-csv results/gh200/stardist/batch_scale_infer.csv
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

MODEL_NAME = "stardist"
IMG_SHAPE = (256, 256)   # StarDist tiles internally, use tile-sized inputs


def make_synthetic_batch(batch_size: int, rng: np.random.Generator) -> np.ndarray:
    """Return (B, H, W) float32 array normalised to [0,1]."""
    batch = np.zeros((batch_size, *IMG_SHAPE), dtype=np.float32)
    for i in range(batch_size):
        img = rng.poisson(10.0, IMG_SHAPE).astype(np.float32)
        for _ in range(25):
            cy, cx = rng.integers(15, IMG_SHAPE[0] - 15), rng.integers(15, IMG_SHAPE[1] - 15)
            r = rng.integers(6, 18)
            yy, xx = np.ogrid[:IMG_SHAPE[0], :IMG_SHAPE[1]]
            mask = (yy - cy) ** 2 + (xx - cx) ** 2 < r ** 2
            img[mask] += rng.uniform(60, 180)
        img = img / img.max()
        batch[i] = img
    return batch


def benchmark_stardist(args):
    try:
        from stardist.models import StarDist2D
        from csbdeep.utils import normalize
    except ImportError as e:
        log.error(f"stardist not available: {e}")
        sys.exit(1)

    gpu_info = get_gpu_info()
    log.info(f"GPU: {gpu_info['gpu_name']}  CUDA: {gpu_info['cuda_version']}  arch: {gpu_info['arch']}")

    log.info("Loading StarDist 2D_versatile_fluo model …")
    # Download weights to scratch if needed (head-node pre-download preferred)
    model = StarDist2D.from_pretrained("2D_versatile_fluo")

    rng = np.random.default_rng(0)
    records = []

    for bs in args.batch_sizes:
        batch = make_synthetic_batch(bs, rng)

        try:
            # Warmup – predict each image individually (StarDist API)
            log.info(f"  batch_size={bs}: warmup …")
            for _ in range(args.warmup_iters):
                for img in batch[:min(2, bs)]:
                    model.predict_instances(img, prob_thresh=0.4)

            log.info(f"  batch_size={bs}: benchmarking ({args.n_iters} iters) …")
            with BenchmarkTimer() as t:
                for _ in range(args.n_iters):
                    for img in batch:
                        model.predict_instances(img, prob_thresh=0.4)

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
        except (torch.cuda.OutOfMemoryError, MemoryError, RuntimeError) as e:
            if "out of memory" in str(e).lower() or isinstance(e, (torch.cuda.OutOfMemoryError, MemoryError)):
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
    parser.add_argument("--batch-sizes", default="1,2,4,8,16,32,64,128",
                        type=lambda s: [int(x) for x in s.split(",")])
    parser.add_argument("--n-iters", type=int, default=10)
    parser.add_argument("--warmup-iters", type=int, default=3)
    parser.add_argument("--output-csv", required=True)
    args = parser.parse_args()

    benchmark_stardist(args)


if __name__ == "__main__":
    main()
