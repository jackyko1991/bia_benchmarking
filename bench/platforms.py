"""Platform registry (config/platforms/*.yaml) and workload config."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List

import yaml

ROOT = Path(__file__).resolve().parents[1]
PLATFORM_DIR = ROOT / "config" / "platforms"
WORKLOAD_CFG = ROOT / "config" / "benchmark_config.yaml"

TIERS = ("workstation", "desktop_unified", "datacenter", "cloud")
BACKENDS = ("cuda", "rocm", "mps", "cpu")
MEMORY_MODELS = ("discrete", "coherent", "unified")
TRANSPORTS = ("local", "ssh", "slurm", "colab")


@dataclass
class Platform:
    name: str
    label: str
    enabled: bool
    tier: str
    arch: str
    vendor: str
    backend: str
    memory_model: str
    transport: str
    gpus_per_node: int
    remote_root: str
    cache_root: str
    env: Dict[str, Any]
    hpcx_profile: str = ""
    slurm: Dict[str, Any] = field(default_factory=dict)
    colab: Dict[str, Any] = field(default_factory=dict)   # transport colab: gpu, high_mem
    warmup: Dict[str, int] = field(default_factory=dict)
    energy: bool = False
    hardware_notes: str = ""

    @property
    def pixi_env(self) -> str:
        return self.env.get("pixi_env", "cuda")

    @property
    def install(self) -> str:
        return self.env.get("install", "pixi")

    def validate(self) -> List[str]:
        errs = []
        for key, allowed in (("tier", TIERS), ("backend", BACKENDS),
                             ("memory_model", MEMORY_MODELS), ("transport", TRANSPORTS)):
            if getattr(self, key) not in allowed:
                errs.append(f"{self.name}: {key}={getattr(self, key)!r} not in {allowed}")
        if self.transport in ("ssh", "slurm") and not self.hpcx_profile:
            errs.append(f"{self.name}: transport {self.transport} needs hpcx_profile")
        if self.transport == "slurm":
            for k in ("gpu_flag",):
                if k not in self.slurm:
                    errs.append(f"{self.name}: slurm.{k} missing")
            if "TBD" in str(self.slurm.get("account", "")):
                errs.append(f"{self.name}: slurm.account is still a placeholder")
        if self.transport == "colab":
            from bench.colab import GPUS

            if str(self.colab.get("gpu", "")).upper() not in GPUS:
                errs.append(f"{self.name}: colab.gpu {self.colab.get('gpu')!r} not in {GPUS}")
        if "TBD" in self.remote_root or "TBD" in self.cache_root:
            errs.append(f"{self.name}: remote_root/cache_root still a placeholder")
        return errs


def load_platforms() -> Dict[str, Platform]:
    out = {}
    for p in sorted(PLATFORM_DIR.glob("*.yaml")):
        d = yaml.safe_load(p.read_text())
        d.setdefault("slurm", {})
        d.setdefault("warmup", {})
        d.setdefault("colab", {})
        out[d["name"]] = Platform(**d)
    return out


def get_platform(name: str) -> Platform:
    plats = load_platforms()
    if name not in plats:
        raise SystemExit(f"unknown platform '{name}'. Known: {', '.join(plats)}")
    return plats[name]


def load_workload() -> Dict[str, Any]:
    return yaml.safe_load(WORKLOAD_CFG.read_text())
