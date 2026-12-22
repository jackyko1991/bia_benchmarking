"""config/platforms/*.yaml load and validate."""

from pathlib import Path

import pytest
import yaml

from bench.platforms import BACKENDS, MEMORY_MODELS, PLATFORM_DIR, TIERS, TRANSPORTS, load_platforms

YAMLS = sorted(PLATFORM_DIR.glob("*.yaml"))
PLATS = load_platforms()


def test_platform_dir_has_yamls():
    assert len(YAMLS) >= 1
    assert len(PLATS) == len(YAMLS)


@pytest.mark.parametrize("path", YAMLS, ids=lambda p: p.stem)
def test_yaml_loads_and_name_matches_file(path: Path):
    d = yaml.safe_load(path.read_text())
    assert d["name"] == path.stem
    p = PLATS[d["name"]]
    assert p.tier in TIERS and p.backend in BACKENDS
    assert p.memory_model in MEMORY_MODELS and p.transport in TRANSPORTS
    assert p.gpus_per_node >= 1
    assert p.pixi_env in ("cuda", "cuda13", "rocm", "mps")
    assert p.install in ("pixi", "pack")


def test_zenith_reports_placeholders():
    # account is known (airr-p149-zenith-gpu); the RDS path stays TBD until first login
    errs = PLATS["zenith_mi355x"].validate()
    assert not any("account" in e for e in errs)
    assert any("remote_root" in e for e in errs)


def test_placeholder_account_is_rejected():
    from dataclasses import replace

    p = replace(PLATS["zenith_mi355x"], slurm={**PLATS["zenith_mi355x"].slurm, "account": "TBD-ZENITH-GPU"})
    assert any("account" in e and "placeholder" in e for e in p.validate())


@pytest.mark.parametrize("name", sorted(n for n in PLATS if n != "zenith_mi355x"))
def test_other_platforms_validate_clean(name):
    assert PLATS[name].validate() == []


def test_backend_matches_vendor():
    for p in PLATS.values():
        expected = {"nvidia": "cuda", "amd": "rocm", "apple": "mps"}[p.vendor]
        assert p.backend == expected, p.name


def test_slurm_platforms_have_gpu_flag_template():
    for p in PLATS.values():
        if p.transport == "slurm":
            assert "{n}" in p.slurm["gpu_flag"], p.name
