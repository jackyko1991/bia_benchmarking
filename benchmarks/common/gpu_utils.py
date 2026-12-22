"""Benchmark record schema and CSV output."""

from __future__ import annotations

import csv
import logging
import math
import os
from dataclasses import asdict, dataclass, fields
from pathlib import Path
from typing import List

log = logging.getLogger(__name__)


@dataclass
class BenchmarkRecord:
    # ── original columns (kept, same order, so old CSVs stay comparable) ──────
    model: str
    hardware: str                # == platform name for new runs (e.g. isambard_gh200)
    mode: str                    # train | infer
    batch_size: int
    n_gpus: int
    throughput_img_per_sec: float
    wall_time_s: float
    peak_gpu_mem_gb: float
    img_shape: str               # e.g. "512x512" or "64x256x256"
    status: str                  # ok | oom | unsupported_op | timeout | error
    gpu_name: str = ""
    cuda_version: str = ""
    arch: str = ""
    note: str = ""
    # ── platform metadata (from config/platforms/<name>.yaml) ────────────────
    platform: str = ""
    tier: str = ""               # workstation | desktop_unified | datacenter
    vendor: str = ""             # nvidia | amd | apple
    backend: str = ""            # cuda | rocm | mps | cpu
    memory_model: str = ""       # discrete | coherent | unified
    # ── software ─────────────────────────────────────────────────────────────
    runtime_version: str = ""    # cuda-12.6 | hip-7.2 | macos-15
    torch_version: str = ""
    gpu_mem_total_gb: float = 0.0
    # ── measurement detail ───────────────────────────────────────────────────
    mem_metric: str = ""         # allocator_peak | driver_alloc | system_used | none
    iter_time_mean_s: float = math.nan
    iter_time_std_s: float = math.nan
    warmup_iters_used: int = 0
    energy_j: float = math.nan
    energy_method: str = "none"  # energy_counter | avg_power_smoothed | none
    error_msg: str = ""
    run_id: str = ""


RECORD_FIELDS = [f.name for f in fields(BenchmarkRecord)]


def platform_meta() -> dict:
    """Platform metadata exported by the runner as BENCH_* env vars."""
    return {
        "platform": os.environ.get("BENCH_PLATFORM", ""),
        "tier": os.environ.get("BENCH_TIER", ""),
        "vendor": os.environ.get("BENCH_VENDOR", ""),
        "memory_model": os.environ.get("BENCH_MEMORY_MODEL", ""),
        "run_id": os.environ.get("BENCH_RUN_ID", ""),
    }


def append_csv(records: List[BenchmarkRecord], path: Path) -> None:
    """Append rows; a file with a different header is never mixed — a new file is used."""
    if not records:
        return
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists():
        with open(path) as f:
            header = f.readline().strip().split(",")
        if header != RECORD_FIELDS:
            path = path.with_name(path.stem + ".v2" + path.suffix)
            log.warning(f"Existing CSV has an older schema; writing to {path}")
    write_header = not path.exists()
    with open(path, "a", newline="") as f:
        w = csv.DictWriter(f, fieldnames=RECORD_FIELDS)
        if write_header:
            w.writeheader()
        for r in records:
            w.writerow(asdict(r))
        f.flush()
        os.fsync(f.fileno())
    log.info(f"Results written → {path}")
