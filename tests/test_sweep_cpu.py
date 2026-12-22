"""CPU end-to-end runs of benchmarks.sweep (subprocess + in-process with a forced failure)."""

import csv
import os
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]


def _rows(path):
    with open(path) as f:
        return list(csv.DictReader(f))


def _run_sweep(args):
    env = {**os.environ, "CUDA_VISIBLE_DEVICES": "", "BENCH_PLATFORM": "pytest_cpu",
           "BENCH_RUN_ID": "test_run"}
    r = subprocess.run([sys.executable, "-m", "benchmarks.sweep", *args], cwd=ROOT, env=env,
                       capture_output=True, text=True, timeout=600)
    assert r.returncode == 0, r.stderr[-3000:]
    return r


COMMON = ["--suite", "batch", "--batch-sizes", "1,2", "--n-iters", "2",
          "--warmup-min", "1", "--warmup-max", "2"]


@pytest.mark.parametrize("model,mode", [("stardist", "infer"), ("noise2void", "train")])
def test_sweep_cpu_subprocess(model, mode, tmp_path):
    out = tmp_path / f"{model}_{mode}.csv"
    _run_sweep([*COMMON, "--model", model, "--mode", mode, "--output-csv", str(out)])
    rows = _rows(out)
    assert [r["batch_size"] for r in rows] == ["1", "2"]
    for r in rows:
        assert r["status"] == "ok", r.get("error_msg")
        assert r["backend"] == "cpu"
        assert r["mode"] == mode and r["model"] == model
        assert r["platform"] == "pytest_cpu" and r["run_id"] == "test_run"
        assert float(r["throughput_img_per_sec"]) > 0
        assert r["mem_metric"] == "none"
        assert 1 <= int(r["warmup_iters_used"]) <= 2


def test_sweep_forced_oom_stops(tmp_path, monkeypatch):
    from benchmarks import sweep, workloads

    calls = []

    def fake_step(self, s):
        bs = s["x"].shape[0]
        calls.append(bs)
        if bs >= 2:
            raise RuntimeError("CUDA out of memory. Tried to allocate 20.00 GiB")

    monkeypatch.setattr(workloads.StarDist, "step", fake_step)
    out = tmp_path / "oom.csv"
    sweep.main([*COMMON[:2], "--model", "stardist", "--mode", "infer", "--batch-sizes", "1,2,4",
                "--n-iters", "2", "--warmup-min", "1", "--warmup-max", "2", "--output-csv", str(out)])
    rows = _rows(out)
    assert [(r["batch_size"], r["status"]) for r in rows] == [("1", "ok"), ("2", "oom")]
    assert "out of memory" in rows[1]["error_msg"]
    assert 4 not in calls                       # sweep stopped after the OOM point


def test_sweep_rejects_unsupported_mode(tmp_path):
    from benchmarks import sweep

    with pytest.raises(SystemExit):
        sweep.main(["--model", "cellpose", "--mode", "train", "--output-csv", str(tmp_path / "x.csv")])


def test_scale_suite_single_process_cpu(tmp_path):
    out = tmp_path / "scale.csv"
    _run_sweep(["--suite", "scale", "--model", "stardist", "--mode", "infer", "--batch-size", "2",
                "--n-iters", "2", "--warmup-min", "1", "--output-csv", str(out)])
    rows = _rows(out)
    assert len(rows) == 1
    r = rows[0]
    assert r["status"] == "ok", r.get("error_msg")
    assert r["n_gpus"] == "1" and r["backend"] == "cpu"
    assert r["note"] == "per_rank_bs=2"


def test_extend_until_oom_doubles_to_max_batch(tmp_path):
    import csv

    from benchmarks import sweep

    out = tmp_path / "ext.csv"
    sweep.main(["--suite", "batch", "--model", "noise2void", "--mode", "infer",
                "--batch-sizes", "1", "--n-iters", "1", "--warmup-min", "1", "--warmup-max", "1",
                "--extend-until-oom", "--max-batch", "8", "--output-csv", str(out)])
    rows = list(csv.DictReader(open(out)))
    assert [int(r["batch_size"]) for r in rows] == [1, 2, 4, 8]
    assert all(r["status"] == "ok" for r in rows)


def test_extend_stops_at_first_failure(tmp_path, monkeypatch):
    import csv

    from benchmarks import sweep, workloads

    real = workloads.Noise2Void.step

    def step(self, s):
        if s["x"].shape[0] >= 4:
            raise RuntimeError("CUDA out of memory. Tried to allocate 1 GiB")
        return real(self, s)

    monkeypatch.setattr(workloads.Noise2Void, "step", step)
    out = tmp_path / "ext_oom.csv"
    sweep.main(["--suite", "batch", "--model", "noise2void", "--mode", "infer",
                "--batch-sizes", "1", "--n-iters", "1", "--warmup-min", "1", "--warmup-max", "1",
                "--extend-until-oom", "--max-batch", "1024", "--output-csv", str(out)])
    rows = [(int(r["batch_size"]), r["status"]) for r in csv.DictReader(open(out))]
    assert rows == [(1, "ok"), (2, "ok"), (4, "oom")]
