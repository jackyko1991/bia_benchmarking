"""Shared GPU / timing utilities for all benchmark scripts."""

import csv
import logging
import os
import platform
import subprocess
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import List, Optional

import torch

log = logging.getLogger(__name__)


@dataclass
class BenchmarkRecord:
    model: str
    hardware: str
    mode: str                    # train | infer
    batch_size: int
    n_gpus: int
    throughput_img_per_sec: float
    wall_time_s: float
    peak_gpu_mem_gb: float
    img_shape: str               # e.g. "512x512" or "64x256x256"
    status: str                  # ok | oom | error
    gpu_name: str = ""
    cuda_version: str = ""
    arch: str = ""
    note: str = ""


def get_gpu_info() -> dict:
    info = {"gpu_name": "cpu", "cuda_version": "n/a", "arch": platform.machine()}
    if not torch.cuda.is_available():
        return info
    info["gpu_name"] = torch.cuda.get_device_name(0)
    info["cuda_version"] = torch.version.cuda or "n/a"
    return info


def reset_peak_memory():
    if torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats()


def peak_memory_gb() -> float:
    if not torch.cuda.is_available():
        return 0.0
    return torch.cuda.max_memory_allocated() / 1e9


def sync():
    if torch.cuda.is_available():
        torch.cuda.synchronize()


class BenchmarkTimer:
    def __enter__(self):
        sync()
        reset_peak_memory()
        self._t0 = time.perf_counter()
        return self

    def __exit__(self, *_):
        sync()
        self.elapsed = time.perf_counter() - self._t0
        self.peak_mem_gb = peak_memory_gb()


def append_csv(records: List[BenchmarkRecord], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    write_header = not path.exists()
    with open(path, "a", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(asdict(records[0]).keys()))
        if write_header:
            w.writeheader()
        for r in records:
            w.writerow(asdict(r))
    log.info(f"Results written → {path}")


def make_oom_record(**kwargs) -> BenchmarkRecord:
    defaults = dict(
        throughput_img_per_sec=0.0,
        wall_time_s=0.0,
        peak_gpu_mem_gb=0.0,
        status="oom",
    )
    return BenchmarkRecord(**{**defaults, **kwargs})
