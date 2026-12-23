"""Backend-neutral device layer: CUDA (NVIDIA), ROCm (AMD, via the torch.cuda API), MPS (Apple),
XLA (Google TPU, via torch_xla), CPU.

Every benchmark script goes through this module instead of calling torch.cuda.* directly,
so timing, memory accounting and error classification are identical on every platform.
"""

from __future__ import annotations

import faulthandler
import functools
import importlib.util
import logging
import os
import platform
import signal
import statistics
import threading
import time
from contextlib import contextmanager
from dataclasses import dataclass, field
from typing import Callable, List, Optional

import torch

# A step killed by `timeout` (SIGTERM) dumps every thread's Python stack first, so a hang
# shows where it was stuck instead of ending as a silent exit 124.
try:
    faulthandler.register(signal.SIGTERM, all_threads=True, chain=True)
except (AttributeError, ValueError, RuntimeError):  # no SIGTERM (Windows) or not main thread
    pass

log = logging.getLogger(__name__)

# ─────────────────────────────────────────────────────────────────────────────
# Backend detection
# ─────────────────────────────────────────────────────────────────────────────


@functools.lru_cache(maxsize=1)
def _xla_available() -> bool:
    """torch_xla is only installed in the `tpu` env; BENCH_BACKEND=cpu forces it off."""
    if os.environ.get("BENCH_BACKEND", "").lower() == "cpu" or importlib.util.find_spec("torch_xla") is None:
        return False
    os.environ.setdefault("PJRT_DEVICE", "TPU")
    try:
        import torch_xla  # noqa: F401
        import torch_xla.runtime as xr
        return xr.device_type() is not None
    except Exception as e:  # noqa: BLE001
        log.warning("torch_xla installed but no XLA device: %s", e)
        return False


def _xm():
    import torch_xla.core.xla_model as xm
    return xm


def xla_step() -> None:
    """End of one step on XLA: cut the lazy graph and dispatch it (asynchronously). torch_xla
    only records operations until this, so without it a timed loop becomes one huge graph."""
    if backend() == "xla":
        import torch_xla
        torch_xla.sync()


def backend() -> str:
    """cuda | rocm | mps | xla | cpu. ROCm builds expose the torch.cuda API with torch.version.hip set."""
    if _xla_available():
        return "xla"
    if torch.cuda.is_available():
        return "rocm" if getattr(torch.version, "hip", None) else "cuda"
    if getattr(torch.backends, "mps", None) and torch.backends.mps.is_available():
        return "mps"
    return "cpu"


def _is_cuda_like() -> bool:
    return backend() in ("cuda", "rocm")


def local_rank() -> int:
    return int(os.environ.get("LOCAL_RANK", 0))


def world_size() -> int:
    return int(os.environ.get("WORLD_SIZE", 1))


def set_device(rank: int = 0) -> None:
    if _is_cuda_like():
        torch.cuda.set_device(rank)


def get_device(rank: Optional[int] = None) -> torch.device:
    b = backend()
    if b in ("cuda", "rocm"):
        return torch.device(f"cuda:{local_rank() if rank is None else rank}")
    if b == "mps":
        return torch.device("mps")
    if b == "xla":
        import torch_xla
        return torch_xla.device()
    return torch.device("cpu")


def dist_backend() -> str:
    """nccl on CUDA and ROCm (RCCL is exposed as 'nccl'); gloo elsewhere."""
    return "nccl" if _is_cuda_like() else "gloo"


def configure(deterministic_algos: bool = False) -> None:
    """Same kernel-selection policy on every platform (cuDNN/MIOpen autotune on)."""
    torch.backends.cudnn.benchmark = True
    if deterministic_algos:
        torch.use_deterministic_algorithms(True)


def sync() -> None:
    b = backend()
    if b in ("cuda", "rocm"):
        torch.cuda.synchronize()
    elif b == "mps":
        torch.mps.synchronize()
    elif b == "xla":
        import torch_xla
        torch_xla.sync()                # flush pending lazy ops
        _xm().wait_device_ops()         # ...and wait until the TPU has run them


# ─────────────────────────────────────────────────────────────────────────────
# Memory: always report which metric was used
# ─────────────────────────────────────────────────────────────────────────────

MEM_METRIC = {
    "cuda": "allocator_peak",   # torch.cuda.max_memory_allocated
    "rocm": "allocator_peak",
    "mps": "driver_alloc",      # peak of polled torch.mps.driver_allocated_memory
    "xla": "xla_peak",          # xm.get_memory_info peak_bytes_used (else bytes_used after sync)
    "cpu": "none",
}


class _MpsPeakPoller:
    """MPS has no peak counter: poll driver_allocated_memory in a thread."""

    def __init__(self, interval_s: float = 0.02):
        self.interval_s = interval_s
        self.peak = 0
        self._stop = threading.Event()
        self._t: Optional[threading.Thread] = None

    def start(self):
        self.peak = torch.mps.driver_allocated_memory()
        self._stop.clear()
        self._t = threading.Thread(target=self._run, daemon=True)
        self._t.start()

    def _run(self):
        while not self._stop.is_set():
            self.peak = max(self.peak, torch.mps.driver_allocated_memory())
            time.sleep(self.interval_s)

    def stop(self) -> int:
        self._stop.set()
        if self._t:
            self._t.join()
        self.peak = max(self.peak, torch.mps.driver_allocated_memory())
        return self.peak


class MemoryTracker:
    def __init__(self):
        self.backend = backend()
        self.metric = MEM_METRIC[self.backend]
        self._mps = _MpsPeakPoller() if self.backend == "mps" else None
        self.peak_gb = 0.0

    def start(self):
        if self.backend in ("cuda", "rocm"):
            torch.cuda.reset_peak_memory_stats()
        elif self._mps:
            self._mps.start()

    def stop(self) -> float:
        if self.backend in ("cuda", "rocm"):
            self.peak_gb = torch.cuda.max_memory_allocated() / 1e9
        elif self._mps:
            self.peak_gb = self._mps.stop() / 1e9
        elif self.backend == "xla":
            m = _xla_mem()
            # peak is process-wide on XLA (no reset): the sweep grows the batch, so it is still
            # the peak of the current, largest batch
            self.peak_gb = (m.get("peak_bytes_used") or m.get("bytes_used") or 0) / 1e9
        return self.peak_gb


def _xla_mem() -> dict:
    try:
        m = _xm().get_memory_info(get_device())
        return dict(m) if not isinstance(m, dict) else m
    except Exception:  # noqa: BLE001
        return {}


def total_device_memory_gb() -> float:
    b = backend()
    if b in ("cuda", "rocm"):
        return torch.cuda.get_device_properties(torch.cuda.current_device()).total_memory / 1e9
    if b == "mps":
        try:
            return torch.mps.recommended_max_memory() / 1e9
        except Exception:
            return 0.0
    if b == "xla":
        return (_xla_mem().get("bytes_limit") or 0) / 1e9
    return 0.0


def empty_cache() -> None:
    b = backend()
    if b in ("cuda", "rocm"):
        torch.cuda.empty_cache()
    elif b == "mps":
        torch.mps.empty_cache()


# ─────────────────────────────────────────────────────────────────────────────
# Error classification
# ─────────────────────────────────────────────────────────────────────────────

STATUSES = ("ok", "oom", "unsupported_op", "timeout", "error")

_OOM_PATTERNS = ("out of memory", "hip out of memory", "mps backend out of memory",
                 "hipErrorOutOfMemory".lower(), "cudnn_status_alloc_failed",
                 "miopenstatusallocfailed", "resource_exhausted", "resource exhausted",
                 "ran out of memory in memory space hbm")
_UNSUPPORTED_PATTERNS = ("not implemented for", "no kernel image is available",
                         "invalid device function", "not currently implemented for the mps",
                         "is not supported on", "hipErrorNoBinaryForGpu".lower(),
                         "miopenstatusunsupportedop", "unsupported operator",
                         "unsupported dtype",
                         # kernel launch larger than CUDA allows (uSAM2 at batch 64, any GPU):
                         # a limit of the software, not of the device's memory
                         "invalid configuration argument")


class BenchTimeout(Exception):
    pass


def classify_exc(e: BaseException) -> str:
    oom_cls = getattr(torch, "OutOfMemoryError", None) or getattr(torch.cuda, "OutOfMemoryError", None)
    if oom_cls is not None and isinstance(e, oom_cls):
        return "oom"
    if isinstance(e, (BenchTimeout, TimeoutError)):
        return "timeout"
    if isinstance(e, NotImplementedError):
        return "unsupported_op"
    msg = str(e).lower()
    if any(p in msg for p in _OOM_PATTERNS):
        return "oom"
    if any(p in msg for p in _UNSUPPORTED_PATTERNS):
        return "unsupported_op"
    return "error"


# ─────────────────────────────────────────────────────────────────────────────
# Timing
# ─────────────────────────────────────────────────────────────────────────────


@dataclass
class TimingResult:
    total_s: float                      # wall time of the timed loop (perf_counter, synced)
    iter_s: List[float] = field(default_factory=list)  # per-iteration device times
    peak_mem_gb: float = 0.0
    mem_metric: str = "none"
    per_iter: bool = True               # False: iter_s is just the mean (no per-step timing)

    @property
    def mean_s(self) -> float:
        return statistics.fmean(self.iter_s) if self.iter_s else self.total_s

    @property
    def std_s(self) -> float:
        if not self.per_iter:       # XLA: unknown, which must not read as "no spread"
            return float("nan")
        return statistics.stdev(self.iter_s) if len(self.iter_s) > 1 else 0.0

    @property
    def cv(self) -> float:
        return self.std_s / self.mean_s if self.mean_s > 0 else 0.0


class _IterClock:
    """Per-iteration timestamps without an extra host sync per iteration on CUDA/ROCm/MPS
    (device events are recorded asynchronously and read once at the end)."""

    def __init__(self):
        b = backend()
        if b in ("cuda", "rocm"):
            self._new = lambda: torch.cuda.Event(enable_timing=True)
        elif b == "mps" and hasattr(torch.mps, "Event"):
            self._new = lambda: torch.mps.Event(enable_timing=True)
        else:
            self._new = None
        self._events = []
        self._cpu = []

    def mark(self):
        if self._new is not None:
            ev = self._new()
            ev.record()
            self._events.append(ev)
        else:
            self._cpu.append(time.perf_counter())

    def intervals(self) -> List[float]:
        if self._new is not None:
            return [a.elapsed_time(b) / 1e3 for a, b in zip(self._events, self._events[1:])]
        return [b - a for a, b in zip(self._cpu, self._cpu[1:])]


def timed_loop(step: Callable[[], None], n_iters: int) -> TimingResult:
    """Run `step` n_iters times. Throughput uses total_s (one sync before and after, same as
    the original benchmarks); per-iteration device times give std/CV."""
    mem = MemoryTracker()
    clock = _IterClock()
    sync()
    mem.start()
    t0 = time.perf_counter()
    clock.mark()
    out, hold = None, backend() == "xla"
    for _ in range(n_iters):
        out = step()    # held until the sync: XLA skips results nobody references
        xla_step()      # no-op off XLA; on XLA one graph per iteration, dispatched async
        if not hold:
            out = None  # elsewhere holding it would add one output to the peak memory
        clock.mark()
    sync()
    total = time.perf_counter() - t0
    del out
    peak = mem.stop()
    # XLA runs steps asynchronously and has no device events: the marks time the queueing, not the
    # work. Only the synced total is a measurement there.
    iter_s = [total / n_iters] if hold else clock.intervals()
    return TimingResult(total_s=total, iter_s=iter_s, peak_mem_gb=peak,
                        mem_metric=mem.metric, per_iter=not hold)


def adaptive_warmup(step: Callable[[], None], min_iters: int = 3, max_iters: int = 20,
                    rel_tol: float = 0.05) -> int:
    """Warm up for at least min_iters, then until the last two iterations agree within rel_tol
    (cuDNN/MIOpen/MPS kernel search can take many iterations). Returns iterations used."""
    times: List[float] = []
    n = 0
    while n < max_iters:
        sync()
        t0 = time.perf_counter()
        out = step()    # noqa: F841  kept alive through the sync (XLA)
        sync()
        del out
        times.append(time.perf_counter() - t0)
        n += 1
        if n >= min_iters and len(times) >= 2:
            a, b = times[-2], times[-1]
            if abs(a - b) <= rel_tol * max(a, b):
                break
    return n


@contextmanager
def deadline(seconds: Optional[float]):
    """Raise BenchTimeout in the main thread if the block exceeds `seconds` (POSIX only)."""
    if not seconds or os.name != "posix":
        yield
        return
    import signal

    def _handler(signum, frame):
        raise BenchTimeout(f"exceeded {seconds:.0f}s")

    old = signal.signal(signal.SIGALRM, _handler)
    signal.setitimer(signal.ITIMER_REAL, seconds)
    try:
        yield
    finally:
        signal.setitimer(signal.ITIMER_REAL, 0)
        signal.signal(signal.SIGALRM, old)


# ─────────────────────────────────────────────────────────────────────────────
# Identification
# ─────────────────────────────────────────────────────────────────────────────


def device_info() -> dict:
    b = backend()
    info = {
        "backend": b,
        "gpu_name": "cpu",
        "runtime_version": "n/a",
        "cuda_version": "n/a",          # kept for old-schema compatibility
        "torch_version": torch.__version__,
        "arch": platform.machine(),
        "gpu_mem_total_gb": 0.0,
        "mem_metric": MEM_METRIC[b],
    }
    if b in ("cuda", "rocm"):
        info["gpu_name"] = torch.cuda.get_device_name(torch.cuda.current_device())
        if b == "rocm":
            info["runtime_version"] = f"hip-{torch.version.hip}"
        else:
            info["runtime_version"] = f"cuda-{torch.version.cuda}"
            info["cuda_version"] = torch.version.cuda or "n/a"
        info["gpu_mem_total_gb"] = round(total_device_memory_gb(), 2)
    elif b == "xla":
        import torch_xla
        info["gpu_name"] = _tpu_name()
        info["runtime_version"] = f"xla-{torch_xla.__version__}"
        info["gpu_mem_total_gb"] = round(total_device_memory_gb(), 2)
    elif b == "mps":
        info["gpu_name"] = f"Apple {platform.processor() or 'arm'} (MPS)"
        info["runtime_version"] = f"macos-{platform.mac_ver()[0]}"
        info["gpu_mem_total_gb"] = round(total_device_memory_gb(), 2)
    return info


def _tpu_name() -> str:
    """e.g. 'TPU v5 lite' (PJRT device kind); falls back to the accelerator env var."""
    try:
        import torch_xla.runtime as xr
        kind = xr.global_runtime_device_attributes()[0].get("device_kind") if hasattr(
            xr, "global_runtime_device_attributes") else None
        if kind:
            return str(kind)
    except Exception:  # noqa: BLE001
        pass
    for k in ("TPU_ACCELERATOR_TYPE", "COLAB_TPU_ADDR", "TPU_NAME"):
        if os.environ.get(k):
            return f"TPU {os.environ[k]}"
    try:
        hw = _xm().xla_device_hw(get_device())
        return "TPU" if hw == "TPU" else f"XLA:{hw}"     # XLA:CPU in local tests
    except Exception:  # noqa: BLE001
        return "TPU"
