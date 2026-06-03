"""
PlantSeg 3D UNet batch-size scaling benchmark.

3D volumes (64×256×256) stress the GPU memory budget — GH200's 144 GB HBM
allows much larger batches than A100 40/80 GB.

Usage:
  python benchmarks/plantseg/batch_scale.py \
    --hardware gh200 --mode train \
    --batch-sizes 1,2,4,8,16,32 \
    --output-csv results/gh200/plantseg/batch_scale_train.csv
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
from benchmarks.plantseg.unet3d import PlantSegUNet3D

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
log = logging.getLogger(__name__)

MODEL_NAME = "plantseg"
VOL_SHAPE = (64, 256, 256)   # D × H × W


def make_batch(batch_size: int, device: torch.device) -> torch.Tensor:
    rng = np.random.default_rng()
    vol = rng.poisson(10.0, (batch_size, 1, *VOL_SHAPE)).astype(np.float32) / 255.0
    return torch.from_numpy(vol).to(device)


def benchmark(args):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    gpu_info = get_gpu_info()
    log.info(f"GPU: {gpu_info['gpu_name']}  CUDA: {gpu_info['cuda_version']}  arch: {gpu_info['arch']}")

    log.info("Building PlantSeg UNet3D …")
    model = PlantSegUNet3D(features=(32, 64, 128, 256)).to(device)
    optimizer = optim.Adam(model.parameters(), lr=1e-4)
    criterion = torch.nn.CrossEntropyLoss()

    records = []

    for bs in args.batch_sizes:
        try:
            batch = make_batch(bs, device)

            if args.mode == "train":
                model.train()
                # Dummy target: binary boundary map
                target = torch.zeros(bs, *VOL_SHAPE, dtype=torch.long, device=device)

                for _ in range(args.warmup_iters):
                    optimizer.zero_grad()
                    loss = criterion(model(batch), target)
                    loss.backward()
                    optimizer.step()

                log.info(f"  batch_size={bs}: training benchmark …")
                with BenchmarkTimer() as t:
                    for _ in range(args.n_iters):
                        optimizer.zero_grad()
                        loss = criterion(model(batch), target)
                        loss.backward()
                        optimizer.step()

            else:  # infer
                model.eval()
                with torch.no_grad():
                    for _ in range(args.warmup_iters):
                        _ = model(batch)

                log.info(f"  batch_size={bs}: inference benchmark …")
                with BenchmarkTimer() as t:
                    with torch.no_grad():
                        for _ in range(args.n_iters):
                            _ = model(batch)

            throughput = bs * args.n_iters / t.elapsed
            vol_str = "x".join(str(d) for d in VOL_SHAPE)
            log.info(
                f"  batch_size={bs}: {throughput:.2f} vol/s  "
                f"mem={t.peak_mem_gb:.2f} GB  time={t.elapsed:.2f}s"
            )
            records.append(
                BenchmarkRecord(
                    model=MODEL_NAME, hardware=args.hardware, mode=args.mode,
                    batch_size=bs, n_gpus=1,
                    throughput_img_per_sec=round(throughput, 4),
                    wall_time_s=round(t.elapsed, 4),
                    peak_gpu_mem_gb=round(t.peak_mem_gb, 4),
                    img_shape=vol_str,
                    status="ok", **gpu_info,
                )
            )
        except (torch.cuda.OutOfMemoryError, RuntimeError) as e:
            if "out of memory" in str(e).lower() or isinstance(e, torch.cuda.OutOfMemoryError):
                log.warning(f"  batch_size={bs}: OOM – stopping.")
                vol_str = "x".join(str(d) for d in VOL_SHAPE)
                records.append(
                    make_oom_record(
                        model=MODEL_NAME, hardware=args.hardware, mode=args.mode,
                        batch_size=bs, n_gpus=1,
                        img_shape=vol_str, **gpu_info,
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
    parser.add_argument("--batch-sizes", default="1,2,4,8,16,32",
                        type=lambda s: [int(x) for x in s.split(",")])
    parser.add_argument("--n-iters", type=int, default=5)
    parser.add_argument("--warmup-iters", type=int, default=2)
    parser.add_argument("--output-csv", required=True)
    args = parser.parse_args()
    benchmark(args)


if __name__ == "__main__":
    main()
