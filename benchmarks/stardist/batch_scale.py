"""
StarDist (PyTorch) batch-size scaling benchmark – inference and training.

No TensorFlow required. Uses native PyTorch StarDist UNet + dual-head model.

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
import torch.optim as optim

sys.path.insert(0, str(Path(__file__).parents[2]))
from benchmarks.common.gpu_utils import (
    BenchmarkRecord, BenchmarkTimer, append_csv, get_gpu_info, make_oom_record,
)
from benchmarks.stardist.stardist_torch import StarDistTorch, stardist_loss

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
log = logging.getLogger(__name__)

MODEL_NAME = "stardist"
IMG_SHAPE = (256, 256)


def make_batch(batch_size: int, device: torch.device):
    rng = np.random.default_rng()
    imgs = rng.poisson(10.0, (batch_size, 1, *IMG_SHAPE)).astype(np.float32) / 255.0
    return torch.from_numpy(imgs).to(device)


def benchmark(args):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    gpu_info = get_gpu_info()
    log.info(f"GPU: {gpu_info['gpu_name']}  CUDA: {gpu_info['cuda_version']}  arch: {gpu_info['arch']}")

    model = StarDistTorch(features=(32, 64, 128, 256)).to(device)
    optimizer = optim.Adam(model.parameters(), lr=1e-4)

    records = []

    for bs in args.batch_sizes:
        try:
            batch = make_batch(bs, device)

            if args.mode == "train":
                model.train()
                prob_target = torch.zeros(bs, 1, *IMG_SHAPE, device=device)
                dist_target = torch.ones(bs, StarDistTorch.N_RAYS, *IMG_SHAPE, device=device) * 5.0
                dist_mask   = (torch.rand(bs, 1, *IMG_SHAPE, device=device) > 0.9).float()

                for _ in range(args.warmup_iters):
                    optimizer.zero_grad()
                    prob, dist = model(batch)
                    stardist_loss(prob, dist, prob_target, dist_target, dist_mask).backward()
                    optimizer.step()

                log.info(f"  batch_size={bs}: training …")
                with BenchmarkTimer() as t:
                    for _ in range(args.n_iters):
                        optimizer.zero_grad()
                        prob, dist = model(batch)
                        stardist_loss(prob, dist, prob_target, dist_target, dist_mask).backward()
                        optimizer.step()

            else:  # infer
                model.eval()
                with torch.no_grad():
                    for _ in range(args.warmup_iters):
                        _ = model(batch)

                log.info(f"  batch_size={bs}: inference …")
                with BenchmarkTimer() as t:
                    with torch.no_grad():
                        for _ in range(args.n_iters):
                            _ = model(batch)

            throughput = bs * args.n_iters / t.elapsed
            log.info(
                f"  batch_size={bs}: {throughput:.1f} img/s  "
                f"mem={t.peak_mem_gb:.2f} GB  time={t.elapsed:.2f}s"
            )
            records.append(
                BenchmarkRecord(
                    model=MODEL_NAME, hardware=args.hardware, mode=args.mode,
                    batch_size=bs, n_gpus=1,
                    throughput_img_per_sec=round(throughput, 3),
                    wall_time_s=round(t.elapsed, 4),
                    peak_gpu_mem_gb=round(t.peak_mem_gb, 4),
                    img_shape=f"{IMG_SHAPE[0]}x{IMG_SHAPE[1]}",
                    status="ok", **gpu_info,
                )
            )
        except (torch.cuda.OutOfMemoryError, RuntimeError) as e:
            if "out of memory" in str(e).lower() or isinstance(e, torch.cuda.OutOfMemoryError):
                log.warning(f"  batch_size={bs}: OOM – stopping.")
                records.append(
                    make_oom_record(
                        model=MODEL_NAME, hardware=args.hardware, mode=args.mode,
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
    parser.add_argument("--mode", default="infer", choices=["infer", "train"])
    parser.add_argument("--batch-sizes", default="1,2,4,8,16,32,64,128,256",
                        type=lambda s: [int(x) for x in s.split(",")])
    parser.add_argument("--n-iters", type=int, default=10)
    parser.add_argument("--warmup-iters", type=int, default=3)
    parser.add_argument("--output-csv", required=True)
    args = parser.parse_args()
    benchmark(args)


if __name__ == "__main__":
    main()
