"""Embarrassingly parallel suite: sharding, barrier, job layout, summary."""

import json
import subprocess

import pytest

from bench import jobs as J
from bench.platforms import load_platforms, load_workload
from benchmarks import ep

PLATS, CFG = load_platforms(), load_workload()
EP = sorted(n for n, p in PLATS.items() if p.ep and p.enabled)


@pytest.mark.parametrize("n,k", [(20000, 16), (10, 3), (2, 4)])
def test_shards_cover_the_dataset(n, k):
    s = [ep.shard_size(n, i, k) for i in range(k)]
    assert sum(s) == n and max(s) - min(s) <= 1


def test_barrier_stops_when_a_peer_failed(tmp_path):
    (tmp_path / "failed_1").touch()
    with pytest.raises(RuntimeError, match="another worker failed"):
        ep.barrier(tmp_path, 0, 2)


def test_barrier_times_out(tmp_path):
    with pytest.raises(Exception, match="1 of 2"):
        ep.barrier(tmp_path, 0, 2, timeout_s=0.1, poll_s=0.05)


def _script(name, n, tmp_path=None):
    p = PLATS[name]
    js = J.build_jobs(p, CFG, "ep", CFG["models"], "rid", per_model_jobs=True)
    job = next(j for j in js if j.n_gpus == n)
    return J.render(p, job, "rid", "/remote", "/cache", slurm=p.transport == "slurm")


@pytest.mark.parametrize("name", EP)
def test_scripts_are_valid_bash(name, tmp_path):
    for n in PLATS[name].ep["gpu_counts"]:
        f = tmp_path / f"{n}.sh"
        f.write_text(_script(name, n))
        subprocess.run(["bash", "-n", str(f)], check=True)


@pytest.mark.parametrize("name,n,nodes,per_node,flag", [
    ("isambard_gh200", 16, 4, 4, "--gpus=16"), ("isambard_gh200", 1, 1, 1, "--gpus=1"),
    ("bmrc_gh200", 4, 2, 2, "--gres=gpu:2"), ("zenith_mi355x", 16, 2, 8, "--gres=gpu:8")])
def test_multi_node_layout(name, n, nodes, per_node, flag):
    t = _script(name, n)
    for h in (f"--nodes={nodes}", f"--ntasks={n}", f"--ntasks-per-node={per_node}", flag):
        assert f"#SBATCH {h}\n" in t


def test_ep_on_cpu_and_summary(tmp_path):
    from analysis import ep as A
    from benchmarks import sweep

    d = tmp_path / "noise2void" / "ep_n1"
    assert sweep.main(["--suite", "ep", "--model", "noise2void", "--batch-size", "2", "--n-items", "5",
                       "--warmup-min", "1", "--warmup-max", "1", "--out-dir", str(d)]) == 0
    r = json.loads((d / "r0.json").read_text())
    assert (r["items"], r["batches"]) == (5, 3)          # padded last batch, real items only
    # two workers, the second slower: efficiency follows the slowest
    d2 = tmp_path / "noise2void" / "ep_n2"
    d2.mkdir()
    for i, end in enumerate((10.0, 20.0)):
        (d2 / f"r{i}.json").write_text(json.dumps({**r, "shard": i, "n_shards": 2, "t_start": 0.0, "t_end": end}))
    df = A.table([tmp_path])
    assert list(df.n_gpus) == [1, 2] and df.efficiency[0] == pytest.approx(1)
    assert df.makespan_s[1] == 20 and df.throughput[1] == pytest.approx(5 / 20)
    (d2 / "r1.json").unlink()
    assert A.summarise(d2)["status"] == "incomplete"
