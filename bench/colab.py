"""Google Colab transport: one throwaway VM per `bench run`, driven by the official Colab CLI.

A Colab runtime is ephemeral and billed (compute units) while it is up, so a run is one
self-contained session:

  colab new (GPU)  →  upload code  →  pixi install + weight prefetch  →  run the job scripts
  in the background, polling for the done marker  →  download results  →  colab stop

`colab stop` runs in a `finally`, so the session is released on success, failure, timeout
or Ctrl-C (unless --keep). The rendered job scripts are the same as for every other
transport; only how they reach the VM differs.

Requirements on this machine: `uv tool install --with keyrings.alt google-colab-cli` (command
`colab`) and one interactive sign-in via `bench setup colab_<gpu>` (the CLI prints a URL, you
paste back a code). bench stores the token in a user-only file (KEYRING_BACKEND), not the OS
keyring, which is often locked in unattended shells. Nothing here ever prompts: without a valid token the first call fails.

Remote commands go through `colab exec`, which runs Python in the VM's Jupyter kernel. A
subprocess there writes to the kernel's own stdout, not to the cell, so each command is
wrapped in a small Python driver that relays the output line by line and prints the exit
code behind a marker, which is how success is read back.
"""

from __future__ import annotations

import os
import shlex
import shutil
import subprocess
import sys
import tarfile
import tempfile
import time
from pathlib import Path
from typing import Optional

from bench.platforms import ROOT, Platform

GPUS = ("T4", "L4", "G4", "A100", "H100")
TPUS = ("V5E1", "V6E1")         # single-chip TPU v5e / v6e (Trillium); need the `tpu` pixi env
RC_MARK = "__BENCH_RC__="
CODE_EXCLUDES = (".git", ".pixi", "results", "figures", "slurm_logs", "runs", "__pycache__",
                 ".snakemake", "data/raw", "data/processed", ".pytest_cache")
POLL_S = 60
# `colab exec` fails after 30 s without kernel output by default; pixi install and the weight
# download are silent for minutes. The wall-clock limit is the subprocess timeout instead.
EXEC_SILENCE_S = 3600
MAX_LOST_POLLS = 15          # give up after this many failed polls in a row (~15 min + timeouts)
INSTALL_MARGIN_S = 2700      # pixi install + weight download on a fresh VM
# Where the CLI keeps its OAuth token. Its default (the OS keyring) fails unattended when the
# keyring is locked, so bench points python-keyring at a user-only file instead (needs
# `uv tool install --with keyrings.alt google-colab-cli`). An explicit PYTHON_KEYRING_BACKEND wins.
KEYRING_BACKEND = "keyrings.alt.file.PlaintextKeyring"


class ColabError(RuntimeError):
    pass


def _cli() -> str:
    exe = shutil.which("colab")
    if not exe:
        raise ColabError("Colab CLI not found. Install it with `uv tool install --with keyrings.alt "
                         "google-colab-cli` and sign in once in a terminal: `bench setup colab_t4`.")
    return exe


def _colab(*args: str, input_: Optional[str] = None, capture: bool = True,
           timeout: Optional[int] = None) -> subprocess.CompletedProcess:
    env = {**os.environ}
    env.setdefault("PYTHON_KEYRING_BACKEND", KEYRING_BACKEND)
    return subprocess.run([_cli(), *args], input=input_, text=True, capture_output=capture,
                          timeout=timeout, env=env)


def driver(cmd: str) -> str:
    """Python run in the Colab kernel: execute `cmd` with bash, relay its output, print rc."""
    return (
        "import subprocess, sys\n"
        f"_p = subprocess.Popen(['bash', '-lc', {cmd!r}], stdout=subprocess.PIPE,\n"
        "                      stderr=subprocess.STDOUT, text=True, bufsize=1)\n"
        "for _l in _p.stdout:\n"
        "    print(_l, end='', flush=True)\n"
        f"print('\\n{RC_MARK}%d' % _p.wait(), flush=True)\n"
    )


def parse_rc(output: str) -> int:
    for line in reversed(output.splitlines()):
        if line.startswith(RC_MARK):
            return int(line[len(RC_MARK):])
    raise ColabError("no exit code from the Colab kernel (session gone?)\n" + output[-2000:])


def code_tarball(dest: Path, include: str = "") -> Path:
    """The repo without VCS, envs, results or run artefacts (what rsync pushes elsewhere).
    `include` keeps one excluded subtree, e.g. this run's job scripts under runs/."""
    def keep(ti: tarfile.TarInfo):
        rel = ti.name.split("/", 1)[1] if "/" in ti.name else ""
        if include and (rel == include or rel.startswith(include + "/")
                        or include.startswith(rel + "/")):
            return ti
        if any(rel == e or rel.startswith(e + "/") for e in CODE_EXCLUDES):
            return None
        return None if ti.name.endswith(".pyc") else ti

    with tarfile.open(dest, "w:gz") as tar:
        tar.add(ROOT, arcname="bia_benchmarking", filter=keep)
    return dest


class Session:
    """One Colab runtime. Use as a context manager: the runtime is stopped on exit."""

    def __init__(self, p: Platform, name: str, keep: bool = False):
        c = p.colab or {}
        self.p, self.name, self.keep = p, name, keep
        self.gpu = str(c.get("gpu", "")).upper()
        self.tpu = str(c.get("tpu", "")).upper()
        self.high_mem = bool(c.get("high_mem", False))
        self.started = False

    # lifecycle ---------------------------------------------------------------
    def __enter__(self) -> "Session":
        accel = ["--tpu", self.tpu] if self.tpu else ["--gpu", self.gpu]
        args = ["new", "-s", self.name, *accel] + (["--high-mem"] if self.high_mem else [])
        print(f"[colab] starting session {self.name} ({accel[1]}{', high-mem' if self.high_mem else ''})")
        try:
            r = _colab(*args, timeout=900)
        except subprocess.TimeoutExpired:
            r = subprocess.CompletedProcess(args, 124, "", "no answer from Colab after 900 s")
        if r.returncode != 0:
            # the request can still be granted minutes later, as an unnamed machine that is billed
            ls = _colab("sessions", timeout=60)
            print(f"[colab] machines on the account now: {(ls.stdout or ls.stderr or '').strip()}\n"
                  "[colab] CHECK `colab sessions` again in ~10 min; stop a leftover with `colab stop -s ENDPOINT`",
                  file=sys.stderr)
            raise ColabError(f"colab new failed ({r.returncode}): {(r.stderr or r.stdout).strip()}")
        self.started = True
        return self

    def __exit__(self, *exc) -> None:
        if not self.started:
            return
        if self.keep:
            print(f"[colab] --keep: session {self.name} left RUNNING (billed). Stop it: colab stop -s {self.name}")
            return
        r = _colab("stop", "-s", self.name, timeout=300)
        state = "stopped" if r.returncode == 0 else f"stop FAILED ({r.returncode}): {(r.stderr or '').strip()}"
        print(f"[colab] session {self.name} {state}")
        if r.returncode != 0:
            print(f"[colab] CHECK `colab sessions` and stop it by hand: it is billed while up", file=sys.stderr)

    # commands ------------------------------------------------------------------
    def sh(self, cmd: str, check: bool = True, quiet: bool = False, timeout: Optional[int] = None) -> str:
        r = _colab("exec", "-s", self.name, "--timeout", str(EXEC_SILENCE_S), input_=driver("set -o pipefail; " + cmd), timeout=timeout)
        out = (r.stdout or "") + (r.stderr or "")
        if r.returncode != 0 and RC_MARK not in out:
            raise ColabError(f"colab exec failed ({r.returncode}): {out[-2000:]}")
        rc = parse_rc(out)
        body = "\n".join(l for l in out.splitlines() if not l.startswith(RC_MARK)).rstrip()
        if not quiet and body:
            print(body)
        if check and rc != 0:
            raise ColabError(f"remote command failed ({rc}): {cmd}")
        return body

    def upload(self, local: Path, remote: str) -> None:
        r = _colab("upload", "-s", self.name, str(local), remote, timeout=3600)
        if r.returncode != 0:
            raise ColabError(f"colab upload failed: {(r.stderr or r.stdout).strip()}")

    def download(self, remote: str, local: Path) -> None:
        r = _colab("download", "-s", self.name, remote, str(local), timeout=3600)
        if r.returncode != 0:
            raise ColabError(f"colab download failed: {(r.stderr or r.stdout).strip()}")


def usage() -> str:
    r = _colab("usage", input_="", timeout=120)   # never waits for a sign-in code
    if r.returncode != 0 or "authorization code" in (r.stdout + r.stderr):
        raise ColabError("Colab is not signed in: run `pixi run bench setup colab_<gpu>` in a terminal first.\n"
                         + (r.stderr or r.stdout).strip())
    return r.stdout.strip()


def signin() -> int:
    """Interactive sign-in (prints a URL, reads the code from this terminal) and shows the balance."""
    return _colab("usage", capture=False).returncode



def run(p: Platform, run_id: str, scripts, remote_root: str, cache_root: str,
        budget_s: int, keep: bool = False) -> Path:
    """Whole Colab run: session up, push, install, run all job scripts, fetch, session down."""
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(line_buffering=True)   # progress lines reach a log file at once
    rel = lambda path: str(path.relative_to(ROOT))  # noqa: E731
    name = f"bia-{p.name.replace('_', '-')}-{run_id.split('_')[0]}"
    out_rel = f"results/{p.name}/{run_id}"
    env = p.pixi_env
    # envs/pixi.sh exports the pixi/uv/HF/torch caches under BENCH_CACHE_ROOT itself
    caches = (f"export BENCH_CACHE_ROOT={shlex.quote(cache_root)} "
              f"CELLPOSE_LOCAL_MODELS_PATH={shlex.quote(cache_root)}/cellpose "
              f"MICROSAM_CACHEDIR={shlex.quote(cache_root)}/microsam INSTANSEG_BIOIMAGEIO_PATH={shlex.quote(cache_root)}/instanseg")
    with tempfile.TemporaryDirectory() as tmp, Session(p, name, keep=keep) as s:
        # 1. code + this run's job scripts (rendered into runs/<platform>/<run_id>/ locally),
        #    in one tarball: no reliance on `colab upload` creating directories
        run_dir_rel = f"runs/{p.name}/{run_id}"
        runner_rel = f"{run_dir_rel}/run_all.sh"
        (ROOT / runner_rel).write_text("\n".join(
            ["#!/bin/bash", f"cd {shlex.quote(remote_root)}", f"mkdir -p {shlex.quote(out_rel)}"]
            + [f"bash {shlex.quote(rel(path))} > {shlex.quote(out_rel)}/log_{j.tag}.txt 2>&1 || true"
               for j, path in scripts]
            + [f"touch {shlex.quote(out_rel)}/.all_done", ""]))
        tgz = code_tarball(Path(tmp) / "code.tgz", include=run_dir_rel)
        print(f"[colab] uploading code ({tgz.stat().st_size / 1e6:.1f} MB)")
        s.upload(tgz, "/content/bia_code.tgz")
        parent = str(Path(remote_root).parent)
        s.sh(f"mkdir -p {shlex.quote(parent)} {shlex.quote(cache_root)} && "
             f"tar xzf /content/bia_code.tgz -C {shlex.quote(parent)} && (nvidia-smi -L 2>/dev/null || ls /dev/accel* /dev/vfio 2>/dev/null || true)")

        # 2. environment + weights (the VM starts empty every time)
        print(f"[colab] installing pixi env '{env}' (a few minutes)")
        s.sh(f"cd {shlex.quote(remote_root)} && {caches} && envs/pixi.sh install --frozen -e {env} 2>&1 | tail -3",
             timeout=3600)
        print("[colab] prefetching model weights")
        s.sh(f"cd {shlex.quote(remote_root)} && {caches} && "
             f"envs/pixi.sh run --frozen -e {env} python -m benchmarks.prefetch", timeout=1800)

        # 3. run in the background; poll so no single exec has to outlive the whole sweep
        # The braces make `&` apply to nohup alone: backgrounding the whole `cd && mkdir && nohup`
        # list left a subshell holding the exec's output pipe, so this exec only returned when
        # every job had finished (T4 run 2026-12-22) and the deadline below was never checked.
        s.sh(f"cd {shlex.quote(remote_root)} && mkdir -p {shlex.quote(out_rel)} && "
             f"{{ setsid nohup bash {shlex.quote(runner_rel)} > {shlex.quote(out_rel)}/run_all.log 2>&1 < /dev/null & }}",
             quiet=True, timeout=300)
        deadline, last = time.time() + budget_s, ""
        print(f"[colab] running {len(scripts)} job(s); hard limit {budget_s / 60:.0f} min")

        def fetch() -> None:
            s.sh(f"cd {shlex.quote(remote_root)} && tar czf /content/bia_results.tgz {shlex.quote(out_rel)}"
                 " || [ $? -eq 1 ]",       # 1: a log grew while it was read, the archive is fine
                 quiet=True, timeout=600)
            local_tgz = Path(tmp) / "results.tgz"
            s.download("/content/bia_results.tgz", local_tgz)
            with tarfile.open(local_tgz) as tar:
                tar.extractall(ROOT, filter="data")

        lost = 0
        while True:
            time.sleep(POLL_S)
            try:     # the sweep does not depend on this connection: a dropped poll must not end it
                st = s.sh(f"cd {shlex.quote(remote_root)} && "
                          f"if [ -f {shlex.quote(out_rel)}/.all_done ]; then echo ALL_DONE; fi; "
                          f"tail -n 1 {shlex.quote(out_rel)}/steps.tsv 2>/dev/null || true", check=False, quiet=True,
                          timeout=300)
                lost = 0
            except (ColabError, subprocess.TimeoutExpired) as e:
                lost += 1
                why = (str(e).strip().splitlines() or ["?"])[-1][:120]
                print(f"[colab] {time.strftime('%H:%M')} no answer ({lost}/{MAX_LOST_POLLS}): {why}", file=sys.stderr)
                if lost >= MAX_LOST_POLLS or time.time() > deadline:
                    raise ColabError(f"lost the machine; steps saved so far are in {out_rel}") from e
                continue
            if "ALL_DONE" in st:
                break
            step = st.strip().splitlines()[-1] if st.strip() else ""
            if step and step != last:
                print(f"[colab] {time.strftime('%H:%M')} finished step: {step}")
                last = step
                try:     # keep every finished step: the machine can disappear at any time
                    fetch()
                except (ColabError, subprocess.TimeoutExpired, tarfile.TarError) as e:
                    print(f"[colab] could not save results yet: {str(e)[-120:]}", file=sys.stderr)
            if time.time() > deadline:
                print("[colab] time limit reached: fetching what exists and stopping the session", file=sys.stderr)
                s.sh("pkill -f run_all.sh || true", check=False, quiet=True)
                break

        # 4. results back
        fetch()
    return ROOT / out_rel
