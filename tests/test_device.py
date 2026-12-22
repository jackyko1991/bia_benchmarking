"""benchmarks.common.device: error classification, timing, deadline; gpu_utils.append_csv."""

import csv
import time

import pytest
import torch

from benchmarks.common import device as dev
from benchmarks.common.gpu_utils import RECORD_FIELDS, BenchmarkRecord, append_csv


# ── classify_exc ────────────────────────────────────────────────────────────


@pytest.mark.parametrize(
    "exc, expected",
    [
        (torch.OutOfMemoryError("anything"), "oom"),
        (RuntimeError("CUDA out of memory. Tried to allocate 2.00 GiB"), "oom"),
        (RuntimeError("HIP out of memory. Tried to allocate 2.00 GiB (GPU 0; 288 GiB total)"), "oom"),
        (RuntimeError("MPS backend out of memory (MPS allocated: 10 GB)"), "oom"),
        (NotImplementedError("op not there"), "unsupported_op"),
        (RuntimeError("\"addmm_impl_cpu_\" not implemented for 'Half'"), "unsupported_op"),
        (RuntimeError("CUDA error: no kernel image is available for execution on the device"),
         "unsupported_op"),
        (dev.BenchTimeout("exceeded 10s"), "timeout"),
        (TimeoutError("slow"), "timeout"),
        (ValueError("bad shape"), "error"),
        (RuntimeError("something else entirely"), "error"),
    ],
)
def test_classify_exc(exc, expected):
    assert dev.classify_exc(exc) == expected


def test_statuses_cover_classifier_outputs():
    assert set(dev.STATUSES) == {"ok", "oom", "unsupported_op", "timeout", "error"}


# ── backend on CPU ──────────────────────────────────────────────────────────


def test_backend_is_cpu_in_tests():
    assert dev.backend() == "cpu"
    assert dev.get_device().type == "cpu"
    assert dev.dist_backend() == "gloo"
    info = dev.device_info()
    assert info["backend"] == "cpu" and info["mem_metric"] == "none"


# ── timing ──────────────────────────────────────────────────────────────────


def test_timed_loop_cpu():
    n = 5
    r = dev.timed_loop(lambda: time.sleep(0.01), n)
    assert len(r.iter_s) == n
    assert r.total_s >= sum(r.iter_s) * 0.99
    assert 0.009 <= r.mean_s <= 0.1
    assert r.std_s >= 0.0
    assert 0.0 <= r.cv < 1.0
    assert r.mem_metric == "none" and r.peak_mem_gb == 0.0


def test_timing_result_single_iter():
    r = dev.TimingResult(total_s=1.0, iter_s=[0.5])
    assert r.mean_s == 0.5 and r.std_s == 0.0 and r.cv == 0.0
    empty = dev.TimingResult(total_s=2.0)
    assert empty.mean_s == 2.0 and empty.cv == 0.0


def test_adaptive_warmup_stable_stops_at_min():
    assert dev.adaptive_warmup(lambda: time.sleep(0.01), min_iters=3, max_iters=20, rel_tol=0.5) == 3


def test_adaptive_warmup_min_one_needs_two_samples():
    assert dev.adaptive_warmup(lambda: time.sleep(0.01), min_iters=1, max_iters=20, rel_tol=0.5) == 2


def test_adaptive_warmup_unstable_hits_max():
    durations = iter([0.001, 0.03] * 50)
    n = dev.adaptive_warmup(lambda: time.sleep(next(durations)), min_iters=2, max_iters=6, rel_tol=0.05)
    assert n == 6


def test_deadline_raises():
    with pytest.raises(dev.BenchTimeout):
        with dev.deadline(0.1):
            time.sleep(2)


def test_deadline_disabled_and_restores_handler():
    import signal

    before = signal.getsignal(signal.SIGALRM)
    with dev.deadline(0):
        time.sleep(0.01)
    with dev.deadline(5):
        pass
    assert signal.getsignal(signal.SIGALRM) == before


# ── append_csv ──────────────────────────────────────────────────────────────


def _rec(**kw):
    base = dict(model="stardist", hardware="test", mode="infer", batch_size=1, n_gpus=1,
                throughput_img_per_sec=1.0, wall_time_s=1.0, peak_gpu_mem_gb=0.0,
                img_shape="256x256", status="ok")
    base.update(kw)
    return BenchmarkRecord(**base)


def test_append_csv_header_and_rows(tmp_path):
    p = tmp_path / "sub" / "out.csv"
    append_csv([_rec(batch_size=1)], p)
    append_csv([_rec(batch_size=2)], p)
    with open(p) as f:
        rows = list(csv.reader(f))
    assert rows[0] == RECORD_FIELDS
    assert len(rows) == 3
    assert [r["batch_size"] for r in csv.DictReader(open(p))] == ["1", "2"]


def test_append_csv_old_header_goes_to_v2(tmp_path):
    p = tmp_path / "batch_scale_infer.csv"
    old = "model,hardware,mode,batch_size,n_gpus,throughput_img_per_sec\nstardist,gh200,infer,1,1,3000\n"
    p.write_text(old)
    append_csv([_rec()], p)
    assert p.read_text() == old                      # never mixed
    v2 = tmp_path / "batch_scale_infer.v2.csv"
    assert v2.exists()
    rows = list(csv.reader(open(v2)))
    assert rows[0] == RECORD_FIELDS and len(rows) == 2
    append_csv([_rec(batch_size=4)], p)              # later appends go to the same v2 file
    assert len(list(csv.reader(open(v2)))) == 3


def test_append_csv_empty_is_noop(tmp_path):
    p = tmp_path / "x.csv"
    append_csv([], p)
    assert not p.exists()
