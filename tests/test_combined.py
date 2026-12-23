"""One dataset over several platforms: shares, scripts, summary."""

import json
import subprocess

import pytest

from bench import combined as C
from bench import jobs as J
from bench.platforms import get_platform, load_workload

USE = {"zenith_mi355x": 8, "bmrc_gh200": 4, "kirpc602": 2, "kirpc541_rtx4000": 1}
CFG = load_workload()


def test_shares_are_complete_and_follow_speed():
    pl = C.plan(USE, ["proportional", "equal"], CFG)
    for by_model in pl["items"].values():
        for m, s in by_model.items():
            assert sum(s.values()) == CFG["ep"]["n_items"][m]
    s = pl["items"]["proportional"]["cellpose"]
    t = [s[n] / (g * get_platform(n).ep["rate"]["cellpose"]) for n, g in USE.items()]
    assert max(t) - min(t) < 3                       # everyone finishes together
    e = pl["items"]["equal"]["cellpose"]
    assert e["zenith_mi355x"] == pytest.approx(8 * e["kirpc541_rtx4000"], abs=8)


@pytest.mark.parametrize("name", sorted(USE))
def test_scripts_are_valid_bash(name, tmp_path):
    p = get_platform(name)
    j = C.build(p, USE[name], C.plan(USE, ["proportional", "equal"], CFG), CFG, "rid")
    f = tmp_path / "x.sh"
    f.write_text(J.render(p, j, "rid", "/remote", "/cache", slurm=p.transport == "slurm"))
    subprocess.run(["bash", "-n", str(f)], check=True)
    assert len(j.steps) == 4


def test_summary_uses_the_slowest_platform(tmp_path):
    from analysis.combined import table

    (tmp_path / "combined").mkdir()
    (tmp_path / "combined" / "rid.json").write_text(json.dumps(
        {"submitted": 100.0, "gpus": {"a": 1, "b": 1}, "items": {"equal": {"m": {"a": 5, "b": 5}}}}))
    for n, (t0, t1) in {"a": (110.0, 120.0), "b": (150.0, 155.0)}.items():
        d = tmp_path / n / "rid" / "m" / "combined_equal"
        d.mkdir(parents=True)
        (d / "r0.json").write_text(json.dumps(dict(
            platform=n, run_id="rid", model="m", n_shards=1, host=n, batch_size=1, n_items_total=5,
            status="ok", t_start=t0, t_end=t1, setup_s=1, energy_j=10)))
    r = table("rid", tmp_path).query("platform == 'ALL'").iloc[0]
    assert (r.compute_s, r.throughput, r.since_submit_s, r.energy_j_per_item) == (10, 1.0, 55, 2)
