"""Embarrassingly parallel suite: one worker process per GPU, each with its own share of a fixed
dataset. Workers never communicate; a file barrier only lines up their start, so the makespan
measures the GPUs and the node, not how long each one took to load its model.

Each worker writes <out-dir>/r<shard>.json; `python -m analysis.ep` combines them.
"""

from __future__ import annotations

import json
import logging
import os
import socket
import time
from pathlib import Path

import torch

from benchmarks import workloads
from benchmarks.common import device as dev
from benchmarks.common.gpu_utils import platform_meta
from benchmarks.common.power import EnergyMeter

log = logging.getLogger("ep")
BARRIER_S = 1800


def shard_size(n_items: int, shard: int, n_shards: int) -> int:
    """Items of one shard; the remainder goes to the first shards."""
    return n_items // n_shards + (1 if shard < n_items % n_shards else 0)


def gpu_index() -> int:
    """SLURM may show a worker only its own GPU or every GPU of the node."""
    if dev.backend() not in ("cuda", "rocm"):
        return 0
    return int(os.environ.get("EP_LOCAL", 0)) % torch.cuda.device_count()


def barrier(d: Path, shard: int, n_shards: int, timeout_s: float = BARRIER_S, poll_s: float = 0.2) -> None:
    (d / f"ready_{shard}").touch()
    t0 = time.time()
    while True:
        # listing the directory (not stat) sees other nodes' files promptly on network filesystems
        names = os.listdir(d)
        bad = [n for n in names if n.startswith("failed_")]
        if bad:
            raise RuntimeError(f"another worker failed before the start: {sorted(bad)}")
        if sum(n.startswith("ready_") for n in names) >= n_shards:
            return
        if time.time() - t0 > timeout_s:
            raise dev.BenchTimeout(f"only {sum(n.startswith('ready_') for n in names)} of {n_shards} workers ready")
        time.sleep(poll_s)


def run(args) -> int:
    t_proc = time.time()
    d = Path(args.out_dir)
    d.mkdir(parents=True, exist_ok=True)
    rec = {**platform_meta(), "model": args.model, "mode": args.mode, "shard": args.shard,
           "n_shards": args.n_shards, "n_items_total": args.n_items, "batch_size": args.batch_size,
           "host": socket.gethostname(), "status": "ok", "error_msg": ""}
    started = False
    try:
        dev.configure()
        g = gpu_index()
        dev.set_device(g)
        device = dev.get_device(g)
        info = dev.device_info()
        rec.update(gpu_index=g, gpu_name=info["gpu_name"], backend=info["backend"])
        n = shard_size(args.n_items, args.shard, args.n_shards)
        n_batches = -(-n // args.batch_size)       # the last batch is padded, only real items count
        w = workloads.get(args.model)
        w.setup(device, args.mode)
        state = w.prepare(args.batch_size, seed=args.shard)
        rec["warmup_iters"] = dev.adaptive_warmup(lambda: w.step(state), args.warmup_min, args.warmup_max)
        rec["setup_s"] = round(time.time() - t_proc, 3)
        meter = EnergyMeter(args.energy, index=g)
        barrier(d, args.shard, args.n_shards)
        started = True
        with meter:
            t0 = time.time()
            for _ in range(n_batches):
                w.step(state)
            dev.sync()
            t1 = time.time()
        rec.update(items=n, batches=n_batches, t_start=t0, t_end=t1,
                   energy_j=None if meter.energy_j != meter.energy_j else round(meter.energy_j, 2),
                   energy_method=meter.method)
        log.info(f"shard {args.shard}/{args.n_shards}: {n} items in {t1 - t0:.2f} s = {n / (t1 - t0):.2f}/s")
    except Exception as e:  # noqa: BLE001 — a failed worker is data; the others finish
        rec.update(status=dev.classify_exc(e), error_msg=f"{type(e).__name__}: {e}"[:300])
        log.error(f"shard {args.shard}: {rec['status']} – {rec['error_msg']}")
        if not started:
            (d / f"failed_{args.shard}").touch()    # do not let the others wait
    tmp = d / f".r{args.shard}.tmp"
    tmp.write_text(json.dumps(rec, indent=1))
    tmp.replace(d / f"r{args.shard}.json")
    return 0 if rec["status"] == "ok" else 1
