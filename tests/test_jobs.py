"""bench.jobs: build_jobs + render for every enabled platform (no network, no submission)."""

import subprocess

import pytest

from bench import jobs as J
from bench.platforms import load_platforms, load_workload

PLATS = load_platforms()
ENABLED = sorted(n for n, p in PLATS.items() if p.enabled)
SUITES = ("smoke", "single", "scale")
CFG = load_workload()
RUN_ID = "20260101-000000_test"
REMOTE_ROOT = "/remote/bia_benchmarking"
CACHE_ROOT = "/scratch/bia_benchmark_cache"


def _jobs(name, suite, per_model=True):
    p = PLATS[name]
    return p, J.build_jobs(p, CFG, suite, CFG["models"], RUN_ID, per_model_jobs=per_model)


def _render(p, job):
    return J.render(p, job, RUN_ID, REMOTE_ROOT, CACHE_ROOT, slurm=p.transport == "slurm")


def _expected_time(seconds):
    m = -(-seconds // 60)
    return f"{m // 60:02d}:{m % 60:02d}:00"


CASES = [(n, s) for n in ENABLED for s in SUITES]


@pytest.mark.parametrize("name,suite", CASES)
def test_render_is_valid_bash(name, suite, tmp_path):
    p, js = _jobs(name, suite)
    assert js
    for j in js:
        text = _render(p, j)
        f = tmp_path / f"{j.tag}.sh"
        f.write_text(text)
        r = subprocess.run(["bash", "-n", str(f)], capture_output=True, text=True)
        assert r.returncode == 0, f"{name}/{j.tag}: {r.stderr}"


@pytest.mark.parametrize("name,suite", CASES)
def test_render_safety_and_order(name, suite):
    p, js = _jobs(name, suite)
    for j in js:
        lines = _render(p, j).splitlines()
        assert lines[0] == "#!/bin/bash"
        assert "set -euo pipefail" in lines
        pre = [i for i, l in enumerate(lines) if "benchmarks.preflight" in l]
        steps = [i for i, l in enumerate(lines) if l.startswith("step ")]
        assert pre, "preflight missing"
        assert len(steps) == len(j.steps)
        if steps:
            assert max(pre) < min(steps)
        # set -e must come before any work happens
        assert lines.index("set -euo pipefail") < min(pre)
        assert any(f"--expect-backend {p.backend}" in lines[i] for i in pre)
        assert lines[-2].startswith('echo "[bench] done') or any(".done_" in l for l in lines)


@pytest.mark.parametrize("name,suite", CASES)
def test_slurm_header(name, suite):
    p, js = _jobs(name, suite)
    for j in js:
        text = _render(p, j)
        hdr = [l for l in text.splitlines() if l.startswith("#SBATCH")]
        if p.transport != "slurm":
            assert hdr == []
            continue
        assert f"#SBATCH {p.slurm['gpu_flag'].format(n=j.n_gpus)}" in hdr
        assert f"#SBATCH --time={_expected_time(j.budget_s)}" in hdr
        has_part = any(h.startswith("#SBATCH --partition=") for h in hdr)
        has_acct = any(h.startswith("#SBATCH --account=") for h in hdr)
        assert has_part == bool(p.slurm.get("partition"))
        assert has_acct == bool(p.slurm.get("account"))
        if p.slurm.get("partition"):
            assert f"#SBATCH --partition={p.slurm['partition']}" in hdr
        if p.slurm.get("account"):
            assert f"#SBATCH --account={p.slurm['account']}" in hdr


@pytest.mark.parametrize("name", ENABLED)
def test_scale_gpu_counts_clipped(name):
    p, js = _jobs(name, "scale")
    expected = [n for n in CFG["scale"]["gpu_counts"] if n <= p.gpus_per_node]
    assert [j.n_gpus for j in js] == expected
    for j in js:
        assert j.tag == f"scale_n{j.n_gpus}"
        for s in j.steps:
            if j.n_gpus > 1:
                assert f"--nproc_per_node={j.n_gpus}" in s.cmd
            else:
                assert "torch.distributed.run" not in s.cmd


def test_smoke_is_one_small_job():
    p, js = _jobs("kirpc541_rtx4000", "smoke")
    assert len(js) == 1 and js[0].n_gpus == 1
    n_steps = sum(len(CFG["modes"][m]) for m in CFG["models"])
    assert len(js[0].steps) == n_steps
    bs = ",".join(map(str, CFG["smoke"]["batch_sizes"]))
    assert all(f"--batch-sizes {bs}" in s.cmd for s in js[0].steps)


def test_single_per_model_vs_one_job():
    _, per = _jobs("bmrc_a100_80gb", "single", per_model=True)
    _, one = _jobs("bmrc_a100_80gb", "single", per_model=False)
    assert [j.tag for j in per] == [f"single_{m}" for m in CFG["models"]]
    assert len(one) == 1 and len(one[0].steps) == sum(len(j.steps) for j in per)


def test_pack_install_renders_unpack_block():
    p = PLATS["bmrc_gh200"]
    assert p.install == "pack"
    text = _render(p, _jobs("bmrc_gh200", "smoke")[1][0])
    assert '$BENCH_CACHE_ROOT/packs/cuda-$(uname -m).sh' in text
    assert "activate.sh" in text and "-o " in text
    assert "envs/pixi.sh shell-hook" not in text


def test_pixi_install_uses_shell_hook():
    p = PLATS["zenith_mi355x"]
    text = _render(p, _jobs("zenith_mi355x", "smoke")[1][0])
    assert "envs/pixi.sh shell-hook --frozen -e rocm" in text
    assert "packs/" not in text
    assert "module load rhel9/default-amdgpu-zenith" in text
    assert "MIOPEN_USER_DB_PATH" in text


def test_scale_jobs_have_dist_preflight():
    p, js = _jobs("zenith_mi355x", "scale")
    for j in js:
        text = _render(p, j)
        has = "--dist" in text
        assert has == (j.n_gpus > 1)


def test_budget_and_cost():
    _, js = _jobs("zenith_mi355x", "single")
    for j in js:
        assert j.budget_s == j.preflight_s + J.SETUP_MARGIN_S + sum(s.budget_s for s in j.steps)
    assert J.gpu_hours_upper_bound(js) == pytest.approx(sum(j.n_gpus * j.budget_s for j in js) / 3600)


def test_preflight_suite():
    p, js = _jobs("kirpc541_rtx4000", "preflight")
    assert len(js) == 1 and js[0].steps == []


def test_unknown_suite():
    with pytest.raises(SystemExit):
        _jobs("kirpc541_rtx4000", "nope")


@pytest.mark.parametrize("s,mb", [("64G", 65536), ("512M", 512), ("1T", 1048576), ("", None), ("x", None)])
def test_parse_mem(s, mb):
    assert J._parse_mem(s) == mb


def test_single_job_preflight_checks_only_its_model():
    # kirpc602 2026-12-22: microsam2_3d OOM in the shared preflight killed the instanseg job too
    p, js = _jobs("kirpc602", "single")
    for j in js:
        assert f"benchmarks.preflight --expect-backend {p.backend} --models {j.models[0]} " in _render(p, j)
    p, js = _jobs("kirpc602", "preflight")
    assert "--models" not in _render(p, js[0])          # standalone preflight checks everything


def test_platform_compile_budgets():
    # Zenith (ROCm/MIOpen JIT) gets a longer preflight and extra seconds on every step
    _, z = _jobs("zenith_mi355x", "smoke")
    _, b = _jobs("bmrc_gh200", "smoke")
    assert z[0].preflight_s == 900 and b[0].preflight_s == J.PREFLIGHT_BUDGET_S
    assert [s.budget_s - 2700 for s in z[0].steps] == [s.budget_s for s in b[0].steps]


def test_rocm_python_shim_only_on_rocm_with_local_scratch():
    # torch's libdrm walks the python prefix on Lustre at every start without this
    from bench.platforms import get_platform

    for name, want in (("zenith_mi355x", True), ("bmrc_gh200", False)):
        p, (_, js) = get_platform(name), _jobs(name, "smoke")
        text = J.render(p, js[0], "r", "/x", "/c", slurm=True)
        assert ("BENCH_LOCAL/py/bin" in text) is want
        if want:   # after activation (needs CONDA_PREFIX), before the first python
            assert text.index("shell-hook") < text.index("BENCH_LOCAL/py/bin") < text.index("python -m benchmarks.preflight")


def test_fetch_cleans_provenance_files_damaged_by_two_writers(tmp_path):
    import json

    from bench.__main__ import _redact_dir

    for name, text in (("a", '{"x": 1}\n "tail": 2}'), ("b", '{"x": '), ("c", '{"x": 3}')):
        (tmp_path / name).mkdir()
        (tmp_path / name / "env.json").write_text(text)
    _redact_dir(tmp_path)
    docs = [json.loads((tmp_path / n / "env.json").read_text()) for n in "abc"]
    assert docs[0] == {"x": 1} and "error" in docs[1] and docs[2] == {"x": 3}
