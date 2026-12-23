"""Low-overhead GPU energy measurement, in-process (no subprocess calls).

Preferred: the hardware energy counter read before and after the timed loop
  - NVIDIA: nvmlDeviceGetTotalEnergyConsumption (mJ, Volta+)
  - AMD:    amdsmi_get_energy_count (accumulator x resolution, uJ)
Fallback: a ~100 ms polling thread over the driver's (smoothed) average power, integrated.
The method used is recorded in `energy_method` so reports never mix the two silently.
Apple / CPU: not measured (energy_j = NaN).
"""

from __future__ import annotations

import logging
import math
import threading
import time
from typing import Optional

from benchmarks.common import device as dev

log = logging.getLogger(__name__)


class _Nvml:
    def __init__(self, index: int):
        import pynvml  # nvidia-ml-py

        pynvml.nvmlInit()
        self.nv = pynvml
        self.h = self._handle(index)

    def _handle(self, index: int):
        """NVML numbers every GPU it can see and ignores CUDA_VISIBLE_DEVICES: with several
        visible, find torch's device by UUID instead of trusting the index."""
        if self.nv.nvmlDeviceGetCount() == 1:
            return self.nv.nvmlDeviceGetHandleByIndex(0)
        import torch

        uuid = str(torch.cuda.get_device_properties(index).uuid)
        return self.nv.nvmlDeviceGetHandleByUUID(uuid if uuid.startswith("GPU-") else f"GPU-{uuid}")

    def energy_j(self) -> Optional[float]:
        try:
            return self.nv.nvmlDeviceGetTotalEnergyConsumption(self.h) / 1e3
        except Exception:
            return None

    def power_w(self) -> Optional[float]:
        try:
            return self.nv.nvmlDeviceGetPowerUsage(self.h) / 1e3
        except Exception:
            return None


class _AmdSmi:
    def __init__(self, index: int):
        import amdsmi

        amdsmi.amdsmi_init()
        self.a = amdsmi
        self.h = self._handle(index)

    def _handle(self, index: int):
        """amdsmi may list every GPU of a shared node, not just the one SLURM allocated: match
        torch's device by PCI address, and refuse to guess (it could be another user's GPU)."""
        handles = self.a.amdsmi_get_processor_handles()
        if len(handles) == 1:
            return handles[0]
        import torch

        pr = torch.cuda.get_device_properties(index)
        want = (pr.pci_domain_id, pr.pci_bus_id, pr.pci_device_id)
        for h in handles:
            dom, bus, rest = str(self.a.amdsmi_get_gpu_device_bdf(h)).split(":")
            if (int(dom, 16), int(bus, 16), int(rest.split(".")[0], 16)) == want:
                return h
        raise RuntimeError(f"no amdsmi device at PCI {want} among {len(handles)} GPUs")

    def energy_j(self) -> Optional[float]:
        try:
            e = self.a.amdsmi_get_energy_count(self.h)
            acc = e.get("energy_accumulator", e.get("power"))
            res = e.get("counter_resolution", 1.0)
            return acc * res / 1e6
        except Exception:
            return None

    def power_w(self) -> Optional[float]:
        try:
            p = self.a.amdsmi_get_power_info(self.h)
            v = p.get("socket_power", p.get("average_socket_power"))
            return float(v) if v not in (None, "N/A") else None
        except Exception:
            return None


def _open_reader(index: int):
    b = dev.backend()
    try:
        if b == "cuda":
            return _Nvml(index)
        if b == "rocm":
            return _AmdSmi(index)
    except Exception as e:
        log.info(f"power: no reader for {b} ({e}); energy not measured")
    return None


class EnergyMeter:
    """with EnergyMeter(enabled) as m: ...   ->  m.energy_j, m.method"""

    def __init__(self, enabled: bool = False, index: Optional[int] = None, poll_s: float = 0.1):
        self.enabled = enabled
        self.index = dev.local_rank() if index is None else index
        self.poll_s = poll_s
        self.energy_j = math.nan
        self.method = "none"
        self._r = _open_reader(self.index) if enabled else None
        self._e0 = None
        self._samples = []
        self._stop = threading.Event()
        self._t = None

    def __enter__(self):
        if not self._r:
            return self
        self._e0 = self._r.energy_j()
        if self._e0 is None:
            self._stop.clear()
            self._t = threading.Thread(target=self._poll, daemon=True)
            self._t.start()
        self._t0 = time.perf_counter()
        return self

    def _poll(self):
        while not self._stop.is_set():
            p = self._r.power_w()
            if p is not None:
                self._samples.append((time.perf_counter(), p))
            time.sleep(self.poll_s)

    def __exit__(self, *_):
        if not self._r:
            return False
        if self._e0 is not None:
            e1 = self._r.energy_j()
            if e1 is not None and e1 >= self._e0:
                self.energy_j = e1 - self._e0
                self.method = "energy_counter"
            return False
        self._stop.set()
        if self._t:
            self._t.join()
        if len(self._samples) >= 2:
            dur = time.perf_counter() - self._t0
            avg = sum(p for _, p in self._samples) / len(self._samples)
            self.energy_j = avg * dur
            self.method = "avg_power_smoothed"
        return False


def measure_energy_per_iter(step, enabled: bool, min_s: float = 2.0, max_iters: int = 10_000):
    """Energy for one iteration of `step`, from a separate loop that runs for >= min_s.

    The NVML/amdsmi counters update every few-100 ms, so the short timed loop itself cannot be
    measured reliably; this extra loop is not part of the throughput number.
    Returns (joules_per_iter, method, iters_used); (nan, "none", 0) when not measured.
    """
    if not enabled:
        return math.nan, "none", 0
    dev.sync()
    n = 0
    with EnergyMeter(True) as m:
        t0 = time.perf_counter()
        while n < max_iters and (time.perf_counter() - t0) < min_s:
            step()
            n += 1
            if n % 4 == 0:
                dev.sync()
        dev.sync()
    if n == 0 or math.isnan(m.energy_j):
        return math.nan, "none", n
    return m.energy_j / n, m.method, n
