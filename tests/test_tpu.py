"""TPU / XLA support: platforms, Colab TPU sessions, setup failures as data, and (in the `tpu`
pixi env only) the XLA timing path on XLA:CPU."""

import csv
import importlib.util
import os
import subprocess
import sys
from pathlib import Path

import pytest

from bench import colab as C
from bench.platforms import Platform, get_platform
from benchmarks import sweep, workloads
from benchmarks.common import device as dev

ROOT = Path(__file__).resolve().parents[1]
HAS_XLA = importlib.util.find_spec("torch_xla") is not None


@pytest.mark.parametrize("msg", ["RESOURCE_EXHAUSTED: Error allocating device buffer",
                                 "Ran out of memory in memory space hbm. Used 17.2G of 15.75G"])
def test_xla_oom_messages_are_oom(msg):
    assert dev.classify_exc(RuntimeError(msg)) == "oom"


@pytest.mark.parametrize("name,tpu", [("colab_tpu_v5e", "V5E1"), ("colab_tpu_v6e", "V6E1")])
def test_tpu_platforms(name, tpu):
    p = get_platform(name)
    assert p.validate() == []
    assert (p.backend, p.pixi_env, p.colab["tpu"], p.energy) == ("xla", "tpu", tpu, False)


def _colab_platform(**colab):
    d = dict(name="x", label="x", enabled=True, tier="cloud", arch="x86_64", vendor="google",
             backend="xla", memory_model="discrete", transport="colab", gpus_per_node=1,
             remote_root="/content/r", cache_root="/content/c", env={"pixi_env": "tpu"},
             colab=colab)
    return Platform(**d)


@pytest.mark.parametrize("colab,err", [({"gpu": "T4", "tpu": "V5E1"}, "exactly one"),
                                       ({}, "exactly one"),
                                       ({"tpu": "V9"}, "not in"),
                                       ({"gpu": "T4"}, None)])
def test_colab_accelerator_validation(colab, err):
    errs = _colab_platform(**colab).validate()
    assert (err is None and not errs) or any(err in e for e in errs), errs


def test_tpu_platform_needs_xla_backend():
    p = _colab_platform(tpu="V5E1")
    p.backend = "cuda"
    assert any("backend: xla" in e for e in p.validate())


def test_session_requests_a_tpu(tmp_path, monkeypatch):
    calls = []
    monkeypatch.setattr(C, "_colab", lambda *a, **k: calls.append(a) or
                        subprocess.CompletedProcess(a, 0, "", ""))
    with C.Session(get_platform("colab_tpu_v6e"), "bia-tpu"):
        pass
    assert calls[0] == ("new", "-s", "bia-tpu", "--tpu", "V6E1")
    assert calls[-1][:3] == ("stop", "-s", "bia-tpu")


class _NoXla(workloads.Workload):
    name = "stardist"
    modes = ("infer",)
    shape = (256, 256)

    def setup(self, device, mode, ddp=False):
        raise NotImplementedError("TorchScript model cannot be moved to XLA")


def test_setup_failure_is_a_row_not_a_crash(tmp_path, monkeypatch):
    monkeypatch.setattr(workloads, "get", lambda n: _NoXla())
    out = tmp_path / "r.csv"
    sweep.main(["--suite", "batch", "--model", "stardist", "--mode", "infer", "--batch-sizes", "1,2",
                "--n-iters", "1", "--warmup-min", "1", "--warmup-max", "1", "--output-csv", str(out)])
    rows = list(csv.DictReader(open(out)))
    assert [(r["batch_size"], r["status"]) for r in rows] == [("1", "unsupported_op")]
    assert "XLA" in rows[0]["error_msg"]


def test_step_outputs_are_returned():
    # XLA only computes tensors still referenced at the sync: every inference step must return
    # its output (training returns the loss) so the timing loop can hold it.
    import torch
    for name in ("stardist", "noise2void", "plantseg"):
        w = workloads.get(name)
        for mode in w.modes:
            w.setup(torch.device("cpu"), mode)
            assert w.step(w.prepare(1)) is not None, (name, mode)


XLA_PROBE = r"""
import time, torch
from benchmarks.common import device as dev
assert dev.backend() == "xla", dev.backend()
d = dev.get_device()
m = torch.nn.Conv2d(32, 32, 3, padding=1)
x = torch.randn(8, 32, 256, 256)
t0 = time.perf_counter()
for _ in range(3):
    m(x)
cpu = (time.perf_counter() - t0) / 3
mx, xx = m.to(d), x.to(d)
dev.adaptive_warmup(lambda: mx(xx), 2, 3)
r = dev.timed_loop(lambda: mx(xx), 3)
print(f"RATIO {cpu / (r.total_s / 3):.3f}")
"""


@pytest.mark.skipif(not HAS_XLA, reason="torch_xla only in the tpu env (pixi run -e tpu test)")
def test_xla_timing_does_real_work():
    # On XLA:CPU the conv cannot beat eager CPU by much. A dropped output would be skipped by XLA
    # and look ~1000x faster (seen before the fix), so a ratio near 1 proves the work is timed.
    env = {k: v for k, v in os.environ.items() if k != "BENCH_BACKEND"}
    env["PJRT_DEVICE"] = "CPU"
    r = subprocess.run([sys.executable, "-c", XLA_PROBE], cwd=ROOT, env=env, capture_output=True,
                       text=True, timeout=600)
    assert r.returncode == 0, r.stderr[-2000:]
    ratio = float(r.stdout.split("RATIO")[-1])
    assert ratio < 5, ratio


def test_xla_step_time_is_the_synced_total_not_queueing(monkeypatch):
    import math
    from benchmarks.common import device as dev

    monkeypatch.setattr(dev, "backend", lambda: "xla")
    monkeypatch.setattr(dev, "xla_step", lambda: None)
    monkeypatch.setattr(dev, "sync", lambda: __import__("time").sleep(0.02))   # the work happens here
    t = dev.timed_loop(lambda: None, 4)
    assert t.mean_s == pytest.approx(t.total_s / 4) and t.mean_s > 0.004
    assert math.isnan(t.std_s)
