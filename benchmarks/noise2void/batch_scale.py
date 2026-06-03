"""
Noise2Void batch-size scaling benchmark (PyTorch UNet, no TF dependency).

Measures training throughput (forward + backward) and inference throughput
as batch size grows, on synthetic fluorescence patches (64×64).

Usage:
  python benchmarks/noise2void/batch_scale.py \
    --hardware gh200 --mode train \
    --batch-sizes 1,2,4,8,16,32,64,128,256,512 \
    --output-csv results/gh200/noise2void/batch_scale_train.csv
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
from benchmarks.noise2void.n2v_model import N2VUNet, make_n2v_batch, n2v_loss

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
log = logging.getLogger(__name__)

MODEL_NAME = "noise2void"
PATCH_SIZE = 64   # N2V trains on small patches


def make_patches(batch_size: int, device: torch.device) -> torch.Tensor:
    rng = np.random.default_rng()
    patches = rng.poisson(10.0, (batch_size, 1, PATCH_SIZE, PATCH_SIZE)).astype(np.float32)
    patches = patches / 255.0
    return torch.from_numpy(patches).to(device)


def benchmark(args):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    gpu_info = get_gpu_info()
    log.info(f"GPU: {gpu_info['gpu_name']}  CUDA: {gpu_info['cuda_version']}  arch: {gpu_info['arch']}")

    model = N2VUNet(features=(32, 64, 128, 256)).to(device)
    optimizer = optim.Adam(model.parameters(), lr=1e-4)

    records = []

    for bs in args.batch_sizes:
        try:
            patches = make_patches(bs, device)

            if args.mode == "train":
                model.train()

                # Warmup
                for _ in range(args.warmup_iters):
                    corrupted, target, mask = make_n2v_batch(patches)
                    corrupted, target, mask = corrupted.to(device), target.to(device), mask.to(device)
                    optimizer.zero_grad()
                    pred = model(corrupted)
                    loss = n2v_loss(pred, target, mask)
                    loss.backward()
                    optimizer.step()

                log.info(f"  batch_size={bs}: training benchmark …")
                with BenchmarkTimer() as t:
                    for _ in range(args.n_iters):
                        corrupted, target, mask = make_n2v_batch(patches)
                        corrupted = corrupted.to(device)
                        target = target.to(device)
                        mask = mask.to(device)
                        optimizer.zero_grad()
                        pred = model(corrupted)
                        loss = n2v_loss(pred, target, mask)
                        loss.backward()
                        optimizer.step()

            else:  # infer
                model.eval()
                with torch.no_grad():
                    for _ in range(args.warmup_iters):
                        _ = model(patches)

                log.info(f"  batch_size={bs}: inference benchmark …")
                with BenchmarkTimer() as t:
                    with torch.no_grad():
                        for _ in range(args.n_iters):
                            _ = model(patches)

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
                    img_shape=f"{PATCH_SIZE}x{PATCH_SIZE}",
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
                        img_shape=f"{PATCH_SIZE}x{PATCH_SIZE}", **gpu_info,
                    )
                )
                break
            raise

    if records:
        append_csv(records, Path(args.output_csv))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--hardware", default="unknown")
    parser.add_argument("--mode", default="train", choices=["train", "infer"])
    parser.add_argument("--batch-sizes", default="1,2,4,8,16,32,64,128,256,512,1024",
                        type=lambda s: [int(x) for x in s.split(",")])
    parser.add_argument("--n-iters", type=int, default=10)
    parser.add_argument("--warmup-iters", type=int, default=3)
    parser.add_argument("--output-csv", required=True)
    args = parser.parse_args()
    benchmark(args)


if __name__ == "__main__":
    main()
