"""Per-run provenance: hardware fingerprint (sysinfo.json) and software environment (env.json).

  python -m benchmarks.common.sysinfo --out results/<platform>/<run_id>

sysinfo.json is what distinguishes e.g. BMRC GH200 (144 GB HBM3e) from Isambard-AI GH200
(HBM3 variant): GPU memory size/type, power limit, clocks, host (LPDDR5X) memory, CPU.
"""

from __future__ import annotations

import argparse
import datetime as _dt
import hashlib
import json
import re
import os
import platform
import shutil
import socket
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]

ENV_PREFIXES = ("CUDA", "NCCL", "RCCL", "HSA", "HIP", "ROCR", "MIOPEN", "PYTORCH", "TORCH",
                "OMP_", "SLURM_JOB", "SLURM_GPUS", "SLURM_CPUS", "SLURM_NODELIST", "BENCH_",
                "PIXI_ENVIRONMENT", "CELLPOSE")


def _run(cmd, timeout=60) -> str:
    exe = shutil.which(cmd[0])
    if not exe:
        return ""
    try:
        return subprocess.run([exe, *cmd[1:]], capture_output=True, text=True,
                              timeout=timeout).stdout
    except Exception as e:  # noqa: BLE001
        return f"<failed: {e}>"


def _meminfo() -> dict:
    out = {}
    try:
        for line in Path("/proc/meminfo").read_text().splitlines():
            k, v = line.split(":", 1)
            if k in ("MemTotal", "MemAvailable", "HugePages_Total", "Hugepagesize"):
                out[k] = v.strip()
    except OSError:
        pass
    return out


def _nvidia() -> dict:
    q = ("name,memory.total,power.limit,power.max_limit,clocks.max.sm,clocks.max.memory,"
         "driver_version,pci.bus_id,compute_cap")
    csv = _run(["nvidia-smi", f"--query-gpu={q}", "--format=csv,noheader"])
    if not csv:
        return {}
    keys = q.split(",")
    gpus = [dict(zip(keys, [c.strip() for c in row.split(",")])) for row in csv.strip().splitlines()]
    return {"gpus": gpus, "smi_q": _run(["nvidia-smi", "-q"]), "topo": _run(["nvidia-smi", "topo", "-m"])}


def _amd() -> dict:
    out = {}
    for name, cmd in {"static": ["amd-smi", "static", "--json"],
                      "metric_power": ["amd-smi", "metric", "--power", "--json"],
                      "topology": ["amd-smi", "topology", "--json"],
                      "rocm_smi": ["rocm-smi", "--showproductname", "--showmeminfo", "vram",
                                   "--showmaxpower", "--json"],
                      "rocminfo": ["rocminfo"]}.items():
        txt = _run(cmd)
        if not txt:
            continue
        try:
            out[name] = json.loads(txt)
        except ValueError:
            out[name] = txt
    return out


def _apple() -> dict:
    if platform.system() != "Darwin":
        return {}
    return {"displays": _run(["system_profiler", "SPDisplaysDataType", "-json"]),
            "hardware": _run(["system_profiler", "SPHardwareDataType", "-json"])}


def _tpu() -> dict:
    """Google TPU host (Colab/Cloud TPU VM): tpu-info ships with torch_xla[tpu]."""
    env = {k: v for k, v in os.environ.items() if k.startswith(("TPU_", "COLAB_TPU", "PJRT_"))}
    if not env and not shutil.which("tpu-info"):
        return {}
    return {"env": env, "tpu_info": _run(["tpu-info"]) if shutil.which("tpu-info") else ""}


def collect_sysinfo() -> dict:
    info = {
        "collected_at": _dt.datetime.now(_dt.timezone.utc).isoformat(),
        "hostname": socket.gethostname(),
        "machine": platform.machine(),
        "system": platform.platform(),
        "python": sys.version,
        "cpu_count": os.cpu_count(),
        "lscpu": _run(["lscpu"]),
        "meminfo": _meminfo(),
        "nvidia": _nvidia(),
        "amd": _amd(),
        "apple": _apple(),
        "tpu": _tpu(),
    }
    try:
        import torch

        from benchmarks.common import device as dev

        info["torch_device"] = dev.device_info()
        if torch.cuda.is_available():
            info["torch_devices"] = [
                {"index": i, "name": torch.cuda.get_device_name(i),
                 "total_memory_gb": round(torch.cuda.get_device_properties(i).total_memory / 1e9, 2),
                 "multi_processor_count": torch.cuda.get_device_properties(i).multi_processor_count,
                 "gcn_arch": getattr(torch.cuda.get_device_properties(i), "gcnArchName", "")}
                for i in range(torch.cuda.device_count())]
    except Exception as e:  # noqa: BLE001
        info["torch_device"] = f"<failed: {e}>"
    return info


def collect_env() -> dict:
    env = {
        "env_vars": {k: v for k, v in sorted(os.environ.items()) if k.startswith(ENV_PREFIXES)},
        "pixi_lock_sha256": "",
        "git_commit": _run(["git", "-C", str(ROOT), "rev-parse", "HEAD"]).strip(),
        "git_dirty": bool(_run(["git", "-C", str(ROOT), "status", "--porcelain"]).strip()),
        "modules": os.environ.get("LOADEDMODULES", ""),
    }
    lock = ROOT / "pixi.lock"
    if lock.exists():
        env["pixi_lock_sha256"] = hashlib.sha256(lock.read_bytes()).hexdigest()
    try:
        from importlib import metadata

        env["packages"] = {d.metadata["Name"]: d.version for d in metadata.distributions()}
    except Exception as e:  # noqa: BLE001
        env["packages"] = f"<failed: {e}>"
    try:
        import torch

        env["torch"] = {
            "version": torch.__version__, "cuda": torch.version.cuda,
            "hip": getattr(torch.version, "hip", None),
            "cudnn": torch.backends.cudnn.version() if torch.backends.cudnn.is_available() else None,
            "nccl": ".".join(map(str, torch.cuda.nccl.version())) if torch.cuda.is_available() else None,
            "arch_list": torch.cuda.get_arch_list() if torch.cuda.is_available() else [],
        }
    except Exception as e:  # noqa: BLE001
        env["torch"] = f"<failed: {e}>"
    return env


# Results are committed to a public repo: drop per-device identifiers (serials, UUIDs).
_ID_LINE = re.compile(r"^(\s*(?:Serial Number|GPU UUID|UUID|Board ID|MIG UUID|GPU Part Number)\s*:).*$",
                      re.MULTILINE | re.IGNORECASE)
_ID_KEYS = re.compile(r"serial|uuid|board_id|unique_id", re.IGNORECASE)


def redact(obj):
    if isinstance(obj, str):
        return _ID_LINE.sub(r"\1 <redacted>", obj)
    if isinstance(obj, dict):
        return {k: ("<redacted>" if _ID_KEYS.search(str(k)) else redact(v)) for k, v in obj.items()}
    if isinstance(obj, list):
        return [redact(v) for v in obj]
    return obj


def main(argv=None):
    p = argparse.ArgumentParser()
    p.add_argument("--out", required=True)
    a = p.parse_args(argv)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    for name, collect in (("sysinfo.json", collect_sysinfo), ("env.json", collect_env)):
        # jobs of one run share the directory and may write at the same moment: replace atomically
        tmp = out / f".{name}.{platform.node()}.{os.getpid()}"
        tmp.write_text(json.dumps(redact(collect()), indent=1, default=str))
        tmp.replace(out / name)
    print(f"wrote {out}/sysinfo.json and env.json")


if __name__ == "__main__":
    sys.path.insert(0, str(ROOT))
    main()
