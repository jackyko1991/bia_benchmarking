"""Fail-fast preflight, run at the start of every job (and as a 5-minute job on new platforms).

  python -m benchmarks.preflight --expect-backend rocm [--min-speedup 3]
  torchrun --nproc_per_node=2 -m benchmarks.preflight --expect-backend rocm --dist

Checks: expected backend present (ROCm: torch.version.hip set); conv2d / conv3d / matmul /
fp16 matmul run on the device and are clearly faster than on CPU (no silent CPU fallback);
every workload builds and runs one forward pass; optional NCCL/RCCL all_reduce.
Exit 0 = pass, 1 = fail. Prints one PASS/FAIL line per check.
"""

from __future__ import annotations

import argparse
import sys
import time
import traceback
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import torch  # noqa: E402

from benchmarks import workloads  # noqa: E402
from benchmarks.common import device as dev  # noqa: E402

FAILS = []


def check(name, fn):
    t0 = time.perf_counter()
    try:
        detail = fn() or ""
        print(f"PASS  {name:<28} {time.perf_counter() - t0:6.2f}s  {detail}", flush=True)
    except Exception as e:  # noqa: BLE001
        FAILS.append(name)
        print(f"FAIL  {name:<28} {type(e).__name__}: {e}", flush=True)
        traceback.print_exc(limit=3)


def _bench(fn, device, reps=5):
    # results are held until the sync: XLA only computes tensors something still references
    # twice: XLA's first graph also creates the inputs and weights, so the second call compiles
    # again (the graph that is then timed). One warm call would time that compile.
    for _ in range(2):
        out = fn()
        if device.type != "cpu":
            dev.sync()
    t0 = time.perf_counter()
    outs = []
    for _ in range(reps):
        outs.append(fn())
        dev.xla_step()
    if device.type != "cpu":
        dev.sync()
    del out, outs
    return (time.perf_counter() - t0) / reps


def op_check(kind, device, min_speedup):
    def make(d, dtype=torch.float32):
        if kind == "conv2d":
            x = torch.randn(16, 32, 256, 256, device=d, dtype=dtype)
            m = torch.nn.Conv2d(32, 32, 3, padding=1).to(d, dtype)
            return lambda: m(x)
        if kind == "conv3d":
            x = torch.randn(2, 16, 32, 128, 128, device=d, dtype=dtype)
            m = torch.nn.Conv3d(16, 16, 3, padding=1).to(d, dtype)
            return lambda: m(x)
        a = torch.randn(2048, 2048, device=d, dtype=dtype)
        return lambda: a @ a

    dtype = torch.float16 if kind == "matmul_fp16" else torch.float32
    with torch.no_grad():
        t_dev = _bench(make(device, dtype), device)
        t_cpu = _bench(make(torch.device("cpu")), torch.device("cpu"), reps=2)
    speedup = t_cpu / t_dev
    if device.type != "cpu" and speedup < min_speedup:
        raise RuntimeError(f"only {speedup:.1f}x faster than CPU (< {min_speedup}x): CPU fallback?")
    return f"{t_dev * 1e3:.2f} ms  ({speedup:.0f}x CPU)"


def main(argv=None):
    p = argparse.ArgumentParser()
    p.add_argument("--expect-backend", choices=["cuda", "rocm", "mps", "xla", "cpu"], required=True)
    p.add_argument("--min-speedup", type=float, default=3.0)
    p.add_argument("--models", default=",".join(workloads.WORKLOADS))
    p.add_argument("--dist", action="store_true", help="also test NCCL/RCCL all_reduce (torchrun)")
    a = p.parse_args(argv)

    rank = dev.local_rank()
    dev.set_device(rank)
    device = dev.get_device(rank)
    info = dev.device_info()
    if rank == 0:
        print(f"preflight: {info}", flush=True)

    def backend_ok():
        if info["backend"] != a.expect_backend:
            raise RuntimeError(f"backend is {info['backend']}, expected {a.expect_backend}")
        if a.expect_backend == "rocm" and not torch.version.hip:
            raise RuntimeError("torch.version.hip not set")
        return f"{info['gpu_name']} {info['runtime_version']}"

    check("backend", backend_ok)
    if FAILS:
        return 1

    if a.dist:
        import torch.distributed as dist

        def allreduce():
            dist.init_process_group(backend=dev.dist_backend())
            t = torch.ones(1 << 20, device=device)
            dist.all_reduce(t)
            dev.sync()
            ws = dist.get_world_size()
            if not torch.allclose(t[:4].cpu(), torch.full((4,), float(ws))):
                raise RuntimeError("all_reduce returned wrong values")
            dist.destroy_process_group()
            return f"{dev.dist_backend()} world={ws}"

        check(f"all_reduce rank{rank}", allreduce)
        return 1 if FAILS else 0

    for kind in ("conv2d", "conv3d", "matmul", "matmul_fp16"):
        check(f"op {kind}", lambda k=kind: op_check(k, device, a.min_speedup))

    for name in a.models.split(","):
        def fwd(n=name):
            # Too big for this device at batch 1, or an op this backend lacks, is a valid result
            # (the sweep records oom / unsupported_op), not a broken platform: report it and go
            # on. Anything else still fails the job.
            w = s = None
            try:
                w = workloads.get(n)
                w.setup(device, "infer")
                s = w.prepare(1)
                out = w.step(s)     # noqa: F841  held through the sync (XLA)
                dev.sync()
                return f"{w.shape_str}"
            except Exception as e:  # noqa: BLE001
                kind = dev.classify_exc(e)
                if kind == "oom":
                    return "OOM at batch 1 (does not fit this device; recorded by the sweep)"
                if kind == "unsupported_op":
                    # e.g. sparse ops / TorchScript on TPU: a result about the model on this backend.
                    # A broken backend still fails the op checks above.
                    return f"UNSUPPORTED on this backend (recorded by the sweep): {str(e)[:120]}"
                raise
            finally:
                del w, s
                dev.empty_cache()

        check(f"model {name}", fwd)

    print(("PREFLIGHT FAILED: " + ", ".join(FAILS)) if FAILS else "PREFLIGHT OK", flush=True)
    return 1 if FAILS else 0


if __name__ == "__main__":
    sys.exit(main())
