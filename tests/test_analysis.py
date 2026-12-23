"""Tests for analysis/ (loading, normalisation, run selection, tables, report smoke test)."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from analysis import load, tables  # noqa: E402
from bench.platforms import load_platforms  # noqa: E402

LEGACY_HEADER = ("model,hardware,mode,batch_size,n_gpus,throughput_img_per_sec,wall_time_s,"
                 "peak_gpu_mem_gb,img_shape,status,gpu_name,cuda_version,arch,note")

LSCPU = "Architecture:  aarch64\nModel name:    Neoverse-V2\nCPU(s):  72\n"


def _new_row(**kw) -> dict:
    row = {f: "" for f in load.RECORD_FIELDS}
    row.update(dict(model="cellpose", hardware="isambard_gh200", mode="infer", n_gpus=1,
                    img_shape="512x512", gpu_name="NVIDIA GH200 120GB", cuda_version="12.6",
                    arch="aarch64", platform="isambard_gh200", tier="datacenter",
                    vendor="nvidia", backend="cuda", memory_model="coherent",
                    mem_metric="allocator_peak", energy_method="energy_counter"))
    row.update(kw)
    return row


@pytest.fixture
def tree(tmp_path: Path) -> Path:
    res = tmp_path / "results"
    # legacy BMRC GH200 (14-column schema) incl. an oom row
    leg = res / "gh200" / "cellpose"
    leg.mkdir(parents=True)
    (leg / "batch_scale_infer.csv").write_text(
        LEGACY_HEADER + "\n"
        "cellpose,gh200,infer,1,1,3.7,2.7,0.75,512x512,ok,NVIDIA GH200 144G HBM3e,12.6,aarch64,\n"
        "cellpose,gh200,infer,8,1,6.2,13.0,1.6,512x512,ok,NVIDIA GH200 144G HBM3e,12.6,aarch64,\n"
        "cellpose,gh200,infer,512,1,0.0,0.0,0.0,512x512,oom,NVIDIA GH200 144G HBM3e,12.6,aarch64,\n")
    (leg / "gpu_scale_infer.csv").write_text(
        LEGACY_HEADER + "\n"
        "cellpose,gh200,infer,64,1,6.5,98,1.7,512x512,ok,NVIDIA GH200 144G HBM3e,12.6,aarch64,\n"
        "cellpose,gh200,infer,64,2,9.5,67,1.7,512x512,ok,NVIDIA GH200 144G HBM3e,12.6,aarch64,\n")

    # two new-schema runs on Isambard GH200: an older and a newer one
    for run_id, thr in (("20261201-090000_single", 5.0), ("20261222-101500_single", 8.0)):
        rdir = res / "isambard_gh200" / run_id
        (rdir / "cellpose").mkdir(parents=True)
        rows = [
            _new_row(batch_size=4, throughput_img_per_sec=thr / 2, wall_time_s=2.0,
                     peak_gpu_mem_gb=1.0, status="ok", iter_time_mean_s=0.5,
                     iter_time_std_s=0.05, energy_j=400.0, run_id=run_id),
            _new_row(batch_size=16, throughput_img_per_sec=thr, wall_time_s=2.0,
                     peak_gpu_mem_gb=2.0, status="ok", iter_time_mean_s=2.0,
                     iter_time_std_s=0.1, energy_j=800.0, run_id=run_id),
            _new_row(batch_size=1024, throughput_img_per_sec="", wall_time_s="",
                     peak_gpu_mem_gb="", status="oom", energy_method="none",
                     error_msg="CUDA out of memory", run_id=run_id),
        ]
        pd.DataFrame(rows, columns=load.RECORD_FIELDS).to_csv(
            rdir / "cellpose" / "batch_scale_infer.csv", index=False)
        (rdir / "sysinfo.json").write_text(json.dumps({
            "hostname": f"nid-{run_id[:8]}", "machine": "aarch64", "cpu_count": 288,
            "lscpu": LSCPU, "meminfo": {"MemTotal": "503316480 kB"},
            "nvidia": {"gpus": [
                {"name": "NVIDIA GH200 120GB", "memory.total": "97871 MiB",
                 "power.limit": "680.00 W", "clocks.max.sm": "1980 MHz",
                 "clocks.max.memory": "2619 MHz", "driver_version": "550.54"}] * 4},
            "torch_device": {"gpu_name": "NVIDIA GH200 120GB", "runtime_version": "cuda-12.6"},
        }))
    return res


@pytest.fixture(scope="module")
def platforms():
    return load_platforms()


def test_normalise_legacy_and_new(tree, platforms):
    df = load.dedupe(load.normalise(load.read_raw(tree), platforms))
    assert set(load.RECORD_FIELDS) <= set(df.columns)

    legacy = df[df["is_legacy"]]
    assert set(legacy["platform"]) == {"bmrc_gh200"}
    assert set(legacy["run_id"]) == {"legacy"}
    assert set(legacy["mem_metric"]) == {"allocator_peak"}
    assert set(legacy["tier"]) == {"datacenter"}
    assert set(legacy["vendor"]) == {"nvidia"}
    assert set(legacy["memory_model"]) == {"coherent"}
    assert set(legacy["arch_class"]) == {"aarch64 + coherent"}
    assert set(legacy["source"]) == {"batch_scale", "gpu_scale"}
    assert legacy["label"].iloc[0] == platforms["bmrc_gh200"].label

    new = df[~df["is_legacy"]]
    assert set(new["run_id"]) == {"20261201-090000_single", "20261222-101500_single"}
    assert new["batch_size"].dtype == "Int64"
    oom = df[df["status"] == "oom"]
    assert len(oom) == 3 and oom["throughput_img_per_sec"].isna().all()


def test_select_runs(tree, platforms):
    df = load.dedupe(load.normalise(load.read_raw(tree), platforms))
    sel = load.select_runs(df)
    isam = sel[sel["platform"] == "isambard_gh200"]
    assert set(isam["run_id"]) == {"20261222-101500_single"}
    # legacy kept: no newer run exists for bmrc_gh200
    assert "bmrc_gh200" in set(sel["platform"])
    assert set(load.select_runs(df, all_runs=True)["run_id"]) >= {
        "20261201-090000_single", "20261222-101500_single", "legacy"}


def test_legacy_dropped_when_newer_run_exists(tree, platforms):
    new = tree / "bmrc_gh200" / "20261222-120000_single" / "cellpose"
    new.mkdir(parents=True)
    pd.DataFrame([_new_row(platform="bmrc_gh200", hardware="bmrc_gh200", batch_size=8,
                           throughput_img_per_sec=7.0, status="ok",
                           run_id="20261222-120000_single")],
                 columns=load.RECORD_FIELDS).to_csv(new / "batch_scale_infer.csv", index=False)
    df = load.load_results(tree, platforms)
    assert "legacy" not in set(df[df["platform"] == "bmrc_gh200"]["run_id"])
    df = load.load_results(tree, platforms, include_legacy=True)
    assert "legacy" in set(df[df["platform"] == "bmrc_gh200"]["run_id"])


def test_peak_throughput_table(tree, platforms):
    df = load.load_results(tree, platforms)
    t = tables.peak_throughput_table(df)
    row = t[(t["platform"] == "isambard_gh200") & (t["model"] == "cellpose")].iloc[0]
    assert row["peak_throughput_img_per_sec"] == 8.0
    assert row["at_batch_size"] == 16
    assert row["iter_time_cv"] == pytest.approx(0.05)
    assert "±" in row["iter_time"]
    leg = t[t["platform"] == "bmrc_gh200"].iloc[0]
    assert leg["peak_throughput_img_per_sec"] == 6.5  # n_gpus==1 row from gpu_scale
    assert leg["arch_class"] == "aarch64 + coherent"
    md = tables.to_markdown(t)
    assert md.startswith("| platform |") and "isambard_gh200" in md


def test_gpu_variant_table(tree, platforms):
    df = load.load_results(tree, platforms)
    sysinfo = load.load_sysinfo(tree)
    assert sysinfo["isambard_gh200"][0] == "20261222-101500_single"
    t = tables.gpu_variant_table(sysinfo, df, platforms).set_index("platform")
    r = t.loc["isambard_gh200"]
    assert r["gpu_name"] == "NVIDIA GH200 120GB"
    assert r["gpu_count"] == 4
    assert r["power_limit"] == "680.00 W"
    assert r["cpu_model"] == "Neoverse-V2"
    assert r["host_mem_total"] == "503316480 kB"
    assert t.loc["bmrc_gh200", "sysinfo_run_id"] == "(none)"
    assert "GH200 144G" in t.loc["bmrc_gh200", "gpu_name"]


def test_report_smoke(tree, tmp_path, platforms):
    from analysis.plot_results import generate_report

    figs = tmp_path / "figs"
    generate_report(tree, figs, platforms=platforms)
    for name in ("peak_throughput.csv", "peak_throughput.md", "gpu_variants.csv",
                 "gpu_variants.md"):
        assert (figs / "tables" / name).exists()
    for name in ("batch_scaling_bmrc_gh200.png", "batch_scaling_isambard_gh200.png",
                 "peak_throughput_by_tier.png", "peak_throughput_by_archclass.png",
                 "throughput_per_gb_allocator_peak.png", "energy_efficiency.png",
                 "status_heatmap.png", "gpu_scaling.png"):
        assert (figs / name).exists(), name


def test_empty_results(tmp_path, platforms):
    from analysis.plot_results import generate_report

    (tmp_path / "results").mkdir()
    df = generate_report(tmp_path / "results", tmp_path / "figs", platforms=platforms)
    assert df.empty
    assert (tmp_path / "figs" / "tables" / "peak_throughput.csv").exists()


# ─────────────────────────────────────────────────────────────────────────────
# Capacity planning (analysis/costs.py)
# ─────────────────────────────────────────────────────────────────────────────

from analysis import costs as costmod  # noqa: E402

COSTS_YAML = """
currency: GBP
electricity_gbp_per_kwh: 0.36
reference_workload: {images_2d: 3600, volumes_3d: 360}
platforms:
  kirpc541_rtx4000:
    {model: owned, capex_gbp: 8760, gpus: 2, lifetime_years: 2, utilisation: 0.5,
     annual_opex_gbp: 876, queue_wait_s: 0}
  isambard_gh200: {model: allocated, gbp_per_gpu_hour: 2.0, queue_wait_s: 600}
  bmrc_gh200: {model: allocated, gbp_per_gpu_hour: 0, queue_wait_s: 1800}
"""


@pytest.fixture
def costs(tmp_path):
    p = tmp_path / "costs.yaml"
    p.write_text(COSTS_YAML)
    return costmod.load_costs(p)


def test_owned_and_allocated_rates(costs):
    owned = costs["platforms"]["kirpc541_rtx4000"]
    # capex 8760 / (2 y * 8760 h * 0.5) = 1.0 £/h ; opex 876 / (8760*0.5) = 0.2 £/h ; / 2 GPUs
    rate, note = costmod.gpu_hour_rate(owned)
    assert rate == pytest.approx(0.6) and note.startswith("owned")
    # 1 img/s -> 3600 img/h -> 0.6/3600 £/img; + 3.6e6 J/img = 1 kWh * 0.36 £
    gbp, note = costmod.cost_per_image(owned, 1.0, 3.6e6, 0.36)
    assert gbp == pytest.approx(0.6 / 3600 + 0.36)
    assert "electricity" in note
    gbp_noe, note = costmod.cost_per_image(owned, 1.0, float("nan"), 0.36)
    assert gbp_noe == pytest.approx(0.6 / 3600) and "not included" in note

    alloc = costs["platforms"]["isambard_gh200"]
    gbp, _ = costmod.cost_per_image(alloc, 2.0, 100.0, 0.36)   # electricity not added
    assert gbp == pytest.approx(2.0 / 7200)


def test_placeholder_flagging(costs):
    import math

    gbp, note = costmod.cost_per_image(costs["platforms"]["bmrc_gh200"], 10.0, 1.0, 0.36)
    assert math.isnan(gbp) and note.startswith(costmod.COST_MISSING)
    owned0 = {"model": "owned", "capex_gbp": 0, "gpus": 1, "lifetime_years": 5,
              "utilisation": 0.3}
    assert costmod.gpu_hour_rate(owned0)[0] is None
    ph = costmod.placeholder_platforms(costs, ["bmrc_gh200", "isambard_gh200", "mac_studio"])
    assert set(ph) == {"bmrc_gh200", "mac_studio"}


def test_queue_wait_measured_vs_default(tmp_path, costs):
    res = tmp_path / "results"
    for run, rows in (("20261222-100000_single",
                       ["a\t1\t1\t2026-12-22T10:00:00\t2026-12-22T10:01:40\tgpu\tn1",
                        "b\t2\t1\t2026-12-22T10:00:00\tN/A\tgpu\t"]),
                      ("20261222-110000_single",
                       ["c\t3\t2\t2026-12-22T11:00:00\t2026-12-22T11:05:00\tgpu\tn2",
                        "d\t4\t4\t2026-12-22T11:00:00\t\tgpu\t"])):
        d = res / "isambard_gh200" / run
        d.mkdir(parents=True)
        (d / "queue.tsv").write_text(
            "tag\tjob_id\tn_gpus\tsubmit\tstart\tpartition\tnode\n" + "\n".join(rows) + "\n")
    measured = costmod.measured_queue_waits(res)
    assert measured["isambard_gh200"] == (pytest.approx(200.0), 2)   # median(100, 300)
    s, src = costmod.queue_wait("isambard_gh200", costs, measured)
    assert s == pytest.approx(200.0) and src.startswith("measured")
    s, src = costmod.queue_wait("bmrc_gh200", costs, measured)
    assert s == 1800 and src == "costs.yaml default"


def test_planning_table(tree, platforms, costs):
    df = load.load_results(tree, platforms)
    plan = costmod.planning_table(df, costs, {}).set_index("platform")
    r = plan.loc["isambard_gh200"]
    # peak point: bs=16, 8 img/s, wall 2 s -> 16 images = 1 iteration; 800 J -> 50 J/img
    assert r["j_per_img"] == pytest.approx(50.0)
    assert r["gbp_per_img"] == pytest.approx(2.0 / (8.0 * 3600))
    assert r["reference_n"] == 3600
    assert r["time_to_solution_s"] == pytest.approx(600 + 3600 / 8.0)
    assert r["queue_source"] == "costs.yaml default"
    legacy = plan.loc["bmrc_gh200"]
    assert pd.isna(legacy["gbp_per_img"]) and costmod.COST_MISSING in legacy["cost_note"]
    assert costmod.is_3d("64x256x256") and not costmod.is_3d("512x512")


def _frontier_tree(tmp_path) -> Path:
    res = tmp_path / "results"
    d = res / "kirpc541_rtx4000" / "20261222-094130_single" / "plantseg"
    d.mkdir(parents=True)
    base = dict(model="plantseg", hardware="kirpc541_rtx4000", platform="kirpc541_rtx4000",
                tier="workstation", vendor="nvidia", memory_model="discrete",
                img_shape="64x256x256", run_id="20261222-094130_single")
    rows = [_new_row(**base, mode="train", batch_size=1, status="oom",
                     throughput_img_per_sec=0, energy_method="none"),
            _new_row(**base, mode="train", batch_size=2, status="oom", energy_method="none"),
            _new_row(**base, mode="infer", batch_size=1, status="ok",
                     throughput_img_per_sec=1.7, wall_time_s=3.0, peak_gpu_mem_gb=3.0),
            _new_row(**base, mode="infer", batch_size=2, status="ok",
                     throughput_img_per_sec=1.8, wall_time_s=5.5, peak_gpu_mem_gb=5.9),
            _new_row(**base, mode="infer", batch_size=4, status="unsupported_op",
                     energy_method="none")]
    for mode in ("train", "infer"):
        pd.DataFrame([r for r in rows if r["mode"] == mode], columns=load.RECORD_FIELDS).to_csv(
            d / f"batch_scale_{mode}.csv", index=False)
    return res


def test_memory_frontier_and_placement(tmp_path, platforms, costs):
    res = _frontier_tree(tmp_path)
    df = load.load_results(res, platforms)
    fr = costmod.memory_frontier(df).set_index(["model", "mode"])
    tr = fr.loc[("plantseg", "train")]
    assert not tr["runnable"] and tr["first_fail_batch"] == 1
    assert tr["summary"] == "cannot run (oom at bs=1)"
    inf = fr.loc[("plantseg", "infer")]
    assert inf["max_ok_batch"] == 2 and inf["first_fail_batch"] == 4
    assert inf["first_fail_status"] == "unsupported_op"
    assert inf["peak_mem_gb_at_max_ok"] == pytest.approx(5.9) and inf["mem_metric"] == "allocator_peak"

    plan = costmod.planning_table(df, costs, {})
    ranked, sentences = costmod.placement(plan, costmod.memory_frontier(df))
    assert "not runnable on kirpc541_rtx4000 (oom at bs=1)" in sentences["plantseg/train"]
    assert "fastest kirpc541_rtx4000" in sentences["plantseg/infer"]
    assert ranked["rank_time"].min() == 1
    md = costmod.placement_markdown(ranked, sentences, costmod.memory_frontier(df), costs,
                                    {"bmrc_gh200": "gbp_per_gpu_hour is 0/placeholder"},
                                    {"kirpc541_rtx4000": "costs.yaml default"})
    assert "placeholders" in md and "bmrc_gh200" in md and "cannot run" in md
    m = costmod.frontier_matrix(costmod.memory_frontier(df))
    assert list(m.columns)[1].startswith("workstation:")


def test_report_writes_planning(tree, tmp_path, platforms):
    from analysis.plot_results import generate_report

    p = tmp_path / "costs.yaml"
    p.write_text(COSTS_YAML)
    figs = tmp_path / "figs"
    generate_report(tree, figs, platforms=platforms, costs_path=p)
    for name in ("planning.csv", "planning.md", "memory_frontier.csv", "memory_frontier.md",
                 "memory_frontier_matrix.md", "placement.csv", "placement.md"):
        assert (figs / "tables" / name).exists(), name
    assert (figs / "placement_scatter.png").exists()
    assert "Placement summary" in (figs / "tables" / "placement.md").read_text()


def test_cuda_launch_limit_is_unsupported_not_error():
    # uSAM2 at batch 64: old CSVs say "error"; new runs and the report say unsupported_op
    from analysis import load
    from benchmarks.common import device as dev

    msg = "CUDA error: invalid configuration argument"
    assert dev.classify_exc(RuntimeError(msg)) == "unsupported_op"
    root = Path(__file__).resolve().parents[1] / "results"
    df = load.load_results(root)
    r = df[(df["model"] == "microsam2") & (df["batch_size"] == 64) & (df["vendor"] == "nvidia")]
    assert len(r) and "error" not in set(r["status"])
