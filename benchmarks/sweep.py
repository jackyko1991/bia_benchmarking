"""Single benchmark entry point for every model, platform and suite.

Batch-size sweep (1 device):
  python -m benchmarks.sweep --suite batch --model stardist --mode infer \
      --batch-sizes 1,2,4,8 --output-csv results/<platform>/<run>/stardist/batch_scale_infer.csv

GPU-count scaling (one process per device):
  torchrun --nproc_per_node=4 -m benchmarks.sweep --suite scale --model plantseg --mode train \
      --batch-size 8 --output-csv results/<platform>/<run>/plantseg/gpu_scale_train.csv

Every point is written to the CSV as soon as it finishes. A point that fails is recorded with
status oom | unsupported_op | timeout | error and ends that model's batch sweep; it never
raises out of the batch suite, so the runner moves on to the next model.
"""

from __future__ import annotations

import argparse
import gc
import logging
import math
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import torch  # noqa: E402

from benchmarks import workloads  # noqa: E402
from benchmarks.common import device as dev  # noqa: E402
from benchmarks.common.gpu_utils import BenchmarkRecord, append_csv, platform_meta  # noqa: E402
from benchmarks.common.power import measure_energy_per_iter  # noqa: E402

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
log = logging.getLogger("sweep")


def _record(args, w, info, bs, n_gpus, **kw) -> BenchmarkRecord:
    meta = platform_meta()
    fields = dict(
        model=w.name, hardware=args.hardware or meta["platform"] or "unknown", mode=args.mode,
        batch_size=bs, n_gpus=n_gpus, img_shape=w.shape_str,
        gpu_name=info["gpu_name"], cuda_version=info["cuda_version"], arch=info["arch"],
        backend=info["backend"], runtime_version=info["runtime_version"],
        torch_version=info["torch_version"], gpu_mem_total_gb=info["gpu_mem_total_gb"],
        mem_metric=info["mem_metric"],
        platform=meta["platform"], tier=meta["tier"], vendor=meta["vendor"],
        memory_model=meta["memory_model"], run_id=meta["run_id"],
    )
    fields.update(kw)  # measured values (e.g. mem_metric from the timer) take precedence
    return BenchmarkRecord(**fields)


def _fail(args, w, info, bs, n_gpus, e, note="") -> BenchmarkRecord:
    status = dev.classify_exc(e)
    msg = f"{type(e).__name__}: {e}".replace("\n", " ")[:300]
    log.warning(f"  batch_size={bs}: {status} – {msg}")
    return _record(args, w, info, bs, n_gpus, throughput_img_per_sec=0.0, wall_time_s=0.0,
                   peak_gpu_mem_gb=0.0, status=status, error_msg=msg, note=note)


def _free():
    gc.collect()
    dev.empty_cache()


# ─────────────────────────────────────────────────────────────────────────────


def _term_as_timeout():
    """The runner's `timeout` sends SIGTERM when a step's budget runs out: turn it into a
    BenchTimeout so the interrupted point is recorded as status=timeout (30 s grace before KILL).
    faulthandler runs first, so a step stuck inside a C++ call still shows where it was."""
    import faulthandler
    import signal

    def _h(signum, frame):
        raise dev.BenchTimeout("step budget exhausted (SIGTERM from runner timeout)")

    faulthandler.unregister(signal.SIGTERM)     # device.py's; re-register to chain to _h
    signal.signal(signal.SIGTERM, _h)
    faulthandler.register(signal.SIGTERM, all_threads=True, chain=True)


def run_batch(args):
    _term_as_timeout()
    dev.configure()
    device = dev.get_device(0)
    dev.set_device(0)
    w = workloads.get(args.model)
    info = dev.device_info()
    log.info(f"{w.name}/{args.mode} on {info['gpu_name']} [{info['backend']} "
             f"{info['runtime_version']}, torch {info['torch_version']}]")
    try:
        w.setup(device, args.mode)
    except Exception as e:  # noqa: BLE001 — e.g. TorchScript/sparse ops on TPU: one row, no crash
        append_csv([_fail(args, w, info, args.batch_sizes[0], 1, e)], Path(args.output_csv))
        log.warning(f"  {w.name}/{args.mode} could not be set up on this device "
                    f"({dev.classify_exc(e)}): {e}")
        return

    total_gb = info["gpu_mem_total_gb"]
    queue = list(args.batch_sizes)
    last_ok = None            # (bs, seconds for warmup+timed loop, peak_gb) of the last ok point
    while queue:
        bs = queue.pop(0)
        state = None
        try:
            with dev.deadline(args.point_timeout):
                state = w.prepare(bs, seed=0)
                n_warm = dev.adaptive_warmup(lambda: w.step(state), args.warmup_min, args.warmup_max)
                t = dev.timed_loop(lambda: w.step(state), args.n_iters)
                j_per_iter, e_method, _ = measure_energy_per_iter(lambda: w.step(state), args.energy)
            point_s = t.total_s * (1 + n_warm / max(args.n_iters, 1))
            last_ok = (bs, point_s, t.peak_mem_gb)
            thr = bs * args.n_iters / t.total_s
            log.info(f"  batch_size={bs}: {thr:.2f} {w.unit}/s  mem={t.peak_mem_gb:.2f} GB "
                     f"({t.mem_metric})  cv={t.cv:.3f}  warmup={n_warm}")
            append_csv([_record(
                args, w, info, bs, 1, throughput_img_per_sec=round(thr, 4),
                wall_time_s=round(t.total_s, 4), peak_gpu_mem_gb=round(t.peak_mem_gb, 4),
                status="ok", mem_metric=t.mem_metric,
                iter_time_mean_s=round(t.mean_s, 6), iter_time_std_s=round(t.std_s, 6),
                warmup_iters_used=n_warm,
                # energy of the timed loop's work (n_iters), measured in a separate >=2 s loop
                energy_j=round(j_per_iter * args.n_iters, 4) if not math.isnan(j_per_iter) else math.nan,
                energy_method=e_method,
            )], Path(args.output_csv))
        except Exception as e:  # noqa: BLE001 — every failure is data
            append_csv([_fail(args, w, info, bs, 1, e)], Path(args.output_csv))
            log.warning(f"  stopping {w.name}/{args.mode} sweep at batch_size={bs}")
            break
        finally:
            state = None
            _free()
        # Push past the configured list until the device memory is the limit.
        if not queue and args.extend_until_oom and last_ok and last_ok[0] == bs:
            nxt = bs * 2
            proj_s = last_ok[1] * 2
            if nxt > args.max_batch:
                log.info(f"  reached --max-batch {args.max_batch}; stopping")
            elif args.point_timeout and proj_s > args.point_timeout:
                log.info(f"  next batch {nxt} would take ~{proj_s:.0f}s > point timeout "
                         f"{args.point_timeout:.0f}s; stopping (time-bound, not memory-bound)")
            elif total_gb and last_ok[2] > 0.97 * total_gb:
                log.info(f"  peak memory {last_ok[2]:.1f} GB ≈ device {total_gb:.1f} GB; stopping")
            else:
                log.info(f"  extending sweep to batch_size={nxt} (until OOM)")
                queue.append(nxt)


def run_scale(args):
    import torch.distributed as dist

    rank, world = dev.local_rank(), dev.world_size()
    dev.configure()
    dev.set_device(rank)
    device = dev.get_device(rank)
    if world > 1:
        dist.init_process_group(backend=dev.dist_backend())
    grank = dist.get_rank() if world > 1 else 0
    w = workloads.get(args.model)
    info = dev.device_info()
    bs = args.batch_size or w.scale_batch_size
    per_rank = max(1, bs // world)
    if grank == 0:
        log.info(f"{w.name}/{args.mode} scale: world={world} global_bs={bs} per_rank={per_rank} "
                 f"on {info['gpu_name']} [{info['backend']}]")

    try:
        w.setup(device, args.mode, ddp=world > 1)
        state = w.prepare(per_rank, seed=grank)
        for _ in range(args.warmup_min):          # fixed count: ranks must stay in step
            w.step(state)
        if world > 1:
            dist.barrier()
        t = dev.timed_loop(lambda: w.step(state), args.n_iters)
        if world > 1:
            dist.barrier()
    except Exception as e:  # noqa: BLE001
        append_csv([_fail(args, w, info, bs, world, e, note=f"rank{grank}")], Path(args.output_csv))
        raise

    # Throughput from the slowest rank; memory = max over ranks; energy = sum over ranks.
    # (energy is a single-device metric, measured in the batch suite only: a time-based
    # energy loop would give ranks different step counts and deadlock DDP)
    vals = torch.tensor([t.total_s, t.peak_mem_gb], device=device)
    if world > 1:
        dist.all_reduce(vals, op=dist.ReduceOp.MAX)
    total_s, peak = vals.tolist()

    if grank == 0:
        thr = per_rank * world * args.n_iters / total_s
        log.info(f"  n_gpus={world}: {thr:.2f} {w.unit}/s  mem/rank={peak:.2f} GB  cv={t.cv:.3f}")
        append_csv([_record(
            args, w, info, bs, world, throughput_img_per_sec=round(thr, 4),
            wall_time_s=round(total_s, 4), peak_gpu_mem_gb=round(peak, 4), status="ok",
            mem_metric=t.mem_metric, iter_time_mean_s=round(t.mean_s, 6),
            iter_time_std_s=round(t.std_s, 6), warmup_iters_used=args.warmup_min,
            note=f"per_rank_bs={per_rank}",
        )], Path(args.output_csv))

    if world > 1:
        dist.destroy_process_group()


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--suite", choices=["batch", "scale", "ep"], default="batch")
    p.add_argument("--model", required=True, choices=sorted(workloads.WORKLOADS))
    p.add_argument("--mode", default="infer", choices=["infer", "train"])
    p.add_argument("--hardware", default="", help="label; defaults to $BENCH_PLATFORM")
    p.add_argument("--batch-sizes", type=lambda s: [int(x) for x in s.split(",")])
    p.add_argument("--batch-size", type=int, default=0, help="scale suite: global batch size; ep: per worker")
    p.add_argument("--n-items", type=int, default=0, help="ep suite: dataset size over all shards")
    p.add_argument("--shard", type=int, default=0)
    p.add_argument("--n-shards", type=int, default=1)
    p.add_argument("--out-dir", default="", help="ep suite: shared directory for barrier + results")
    p.add_argument("--n-iters", type=int)
    p.add_argument("--warmup-min", type=int, default=3)
    p.add_argument("--warmup-max", type=int, default=20)
    p.add_argument("--point-timeout", type=float, default=0, help="seconds per batch-size point (0=off)")
    p.add_argument("--energy", action="store_true", help="measure GPU energy (NVML/amdsmi)")
    p.add_argument("--extend-until-oom", action="store_true",
                   help="after the list, keep doubling the batch until OOM / memory full / time cap")
    p.add_argument("--max-batch", type=int, default=1 << 16)
    p.add_argument("--output-csv", default="")
    args = p.parse_args(argv)

    w = workloads.get(args.model)
    if args.mode not in w.modes:
        p.error(f"{args.model} supports modes {w.modes}")
    args.batch_sizes = args.batch_sizes or list(w.default_batch_sizes)
    args.n_iters = args.n_iters or w.default_n_iters

    if args.suite == "ep":
        from benchmarks import ep

        if not (args.out_dir and args.batch_size and args.n_items):
            p.error("--suite ep needs --out-dir, --batch-size and --n-items")
        return ep.run(args)
    if not args.output_csv:
        p.error("--output-csv is required")
    (run_batch if args.suite == "batch" else run_scale)(args)


if __name__ == "__main__":
    sys.exit(main())
