"""Run commands and move files on a platform: local, or remote through an hpcx profile.

Remote commands go through hpcx (`<profile> "<one shell string>"`), which reuses the login you
made yourself (BMRC/Zenith ControlMaster, Isambard clifton cert) and never prompts. hpcx joins
its arguments with spaces like ssh does, so a remote command is always passed as ONE string.
File sync uses rsync to the live host alias that `<profile> status` reports.
"""

from __future__ import annotations

import re
import shlex
import shutil
import subprocess
import sys
from functools import lru_cache
from pathlib import Path

from bench.platforms import ROOT, Platform

SYNC_EXCLUDES = [".git/", ".pixi/", "results/", "figures/", "slurm_logs/", "__pycache__/",
                 ".snakemake/", "*.pyc", "data/raw/", "data/processed/"]


class TransportError(RuntimeError):
    pass


def _hpcx(p: Platform, cmd: str, capture: bool, check: bool = True,
          timeout: int | None = None) -> subprocess.CompletedProcess:
    if not shutil.which(p.hpcx_profile):
        raise TransportError(f"hpcx command '{p.hpcx_profile}' not found (HPC-Proxy-Command install.sh)")
    r = subprocess.run([p.hpcx_profile, f"bash -lc {shlex.quote(cmd)}"], text=True,
                       capture_output=capture, timeout=timeout)
    if r.returncode == 255:
        raise TransportError(f"{p.hpcx_profile}: no live login. In a terminal run: {p.hpcx_profile} start")
    if check and r.returncode != 0:
        raise TransportError(f"{p.hpcx_profile} command failed ({r.returncode}): {cmd}\n{r.stderr or ''}")
    return r


def run(p: Platform, cmd: str, capture: bool = False, check: bool = True,
        timeout: int | None = None) -> subprocess.CompletedProcess:
    """Run a shell command on the platform (in its login environment)."""
    if p.transport == "local":
        r = subprocess.run(["bash", "-lc", cmd], text=True, capture_output=capture, timeout=timeout)
        if check and r.returncode != 0:
            raise TransportError(f"local command failed ({r.returncode}): {cmd}\n{r.stderr or ''}")
        return r
    return _hpcx(p, cmd, capture, check, timeout)


@lru_cache(maxsize=None)
def resolve(p_name: str, expr: str) -> str:
    """Expand a path expression (~, $VARS) on the target itself."""
    from bench.platforms import get_platform

    p = get_platform(p_name)
    if p.transport == "local":
        if expr in (".", ""):
            return str(ROOT)
        r = subprocess.run(["bash", "-c", f'echo {expr}'], text=True, capture_output=True)
        return r.stdout.strip()
    r = run(p, f'echo {expr}', capture=True)
    out = r.stdout.strip().splitlines()
    if not out:
        raise TransportError(f"could not resolve {expr} on {p.name}")
    return out[-1]


@lru_cache(maxsize=None)
def live_host(profile: str) -> str:
    """First host alias that `<profile> status` reports as up."""
    r = subprocess.run([profile, "status"], text=True, capture_output=True)
    for line in r.stdout.splitlines():
        m = re.match(r"^(\S+): up\b", line)
        if m:
            return m.group(1)
    raise TransportError(f"{profile}: no live login. In a terminal run: {profile} start")


def _rsync(args):
    r = subprocess.run(["rsync", "-az", "--info=stats0", "-e", "ssh -o BatchMode=yes", *args], text=True)
    if r.returncode != 0:
        raise TransportError(f"rsync failed ({r.returncode})")


def push_code(p: Platform, remote_root: str) -> None:
    """Copy the repo (code + config + lock, no results/envs) to the platform."""
    if p.transport == "local":
        return
    host = live_host(p.hpcx_profile)
    run(p, f"mkdir -p {shlex.quote(remote_root)}/slurm_logs")
    excl = [f"--exclude={e}" for e in SYNC_EXCLUDES]
    _rsync([*excl, f"{ROOT}/", f"{host}:{remote_root}/"])


def push_file(p: Platform, local: Path, remote_path: str) -> None:
    if p.transport == "local":
        return
    host = live_host(p.hpcx_profile)
    _rsync([str(local), f"{host}:{remote_path}"])


def fetch_results(p: Platform, remote_root: str) -> Path:
    dest = ROOT / "results" / p.name
    dest.mkdir(parents=True, exist_ok=True)
    if p.transport == "local":
        return dest
    host = live_host(p.hpcx_profile)
    _rsync([f"{host}:{remote_root}/results/{p.name}/", f"{dest}/"])
    logs = ROOT / "slurm_logs" / p.name
    logs.mkdir(parents=True, exist_ok=True)
    try:
        _rsync(["--include=*_" + p.name + "_*", "--exclude=*", f"{host}:{remote_root}/slurm_logs/", f"{logs}/"])
    except TransportError as e:
        print(f"(logs not fetched: {e})", file=sys.stderr)
    return dest
