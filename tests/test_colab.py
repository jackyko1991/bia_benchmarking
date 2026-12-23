"""Colab transport, against a fake `colab` CLI (no network, no Google account)."""

from __future__ import annotations

import os
import stat
import subprocess
import sys
import tarfile
from pathlib import Path

import pytest

from bench import colab as C
from bench.platforms import ROOT, get_platform

FAKE = r"""#!/usr/bin/env python3
# Fake Colab CLI: logs every call; `exec` runs the driver locally; `new` can be told to fail.
import os, subprocess, sys
log = os.environ["FAKE_COLAB_LOG"]
with open(log, "a") as f:
    f.write(" ".join(sys.argv[1:]) + "\n")
cmd = sys.argv[1]
if cmd == "new" and os.environ.get("FAKE_COLAB_NEW_FAIL"):
    print("no GPU available", file=sys.stderr); sys.exit(3)
if cmd == "exec":
    code = sys.stdin.read()
    if os.environ.get("FAKE_COLAB_EXEC_FAIL"):
        sys.exit(1)
    sys.exit(subprocess.run([sys.executable, "-c", code]).returncode)
if cmd == "usage":
    print("Compute units: 100.0  (fake)")
sys.exit(0)
"""


@pytest.fixture
def fake_colab(tmp_path, monkeypatch):
    bindir = tmp_path / "bin"
    bindir.mkdir()
    exe = bindir / "colab"
    exe.write_text(FAKE)
    exe.chmod(exe.stat().st_mode | stat.S_IEXEC)
    log = tmp_path / "calls.log"
    log.write_text("")
    monkeypatch.setenv("PATH", f"{bindir}{os.pathsep}{os.environ['PATH']}")
    monkeypatch.setenv("FAKE_COLAB_LOG", str(log))
    return log


def test_driver_relays_output_and_exit_code():
    for cmd, rc in (("echo hello; exit 0", 0), ("echo oops >&2; exit 7", 7)):
        out = subprocess.run([sys.executable, "-c", C.driver(cmd)], capture_output=True, text=True).stdout
        assert C.parse_rc(out) == rc
        assert ("hello" if rc == 0 else "oops") in out   # stderr is relayed too


def test_parse_rc_without_marker_is_an_error():
    with pytest.raises(C.ColabError):
        C.parse_rc("kernel died")


def test_code_tarball_excludes_artefacts_but_keeps_this_runs_scripts(tmp_path):
    run_rel = "runs/colab_t4/20990101-000000_smoke"
    (ROOT / run_rel).mkdir(parents=True, exist_ok=True)
    (ROOT / run_rel / "smoke.sh").write_text("echo hi\n")
    try:
        tgz = C.code_tarball(tmp_path / "c.tgz", include=run_rel)
        names = set(tarfile.open(tgz).getnames())
    finally:
        (ROOT / run_rel / "smoke.sh").unlink()
        (ROOT / run_rel).rmdir()
    assert "bia_benchmarking/pixi.lock" in names
    assert "bia_benchmarking/benchmarks/workloads.py" in names
    assert any(n.startswith("bia_benchmarking/envs/wheels/sam2-") for n in names)
    assert f"bia_benchmarking/{run_rel}/smoke.sh" in names
    assert not any(n.startswith(("bia_benchmarking/.git/", "bia_benchmarking/results/",
                                 "bia_benchmarking/.pixi/")) for n in names)
    assert not any(n.startswith("bia_benchmarking/runs/") and run_rel not in n
                   and n.count("/") > 3 for n in names)


def test_session_is_stopped_even_when_the_run_fails(fake_colab):
    p = get_platform("colab_t4")
    with pytest.raises(RuntimeError):
        with C.Session(p, "bia-test"):
            raise RuntimeError("boom")
    calls = fake_colab.read_text().splitlines()
    assert calls[0].startswith("new -s bia-test --gpu T4")
    assert calls[-1] == "stop -s bia-test"


def test_keep_leaves_the_session_running(fake_colab):
    with C.Session(get_platform("colab_t4"), "bia-keep", keep=True):
        pass
    assert not any(c.startswith("stop") for c in fake_colab.read_text().splitlines())


def test_failed_start_does_not_call_stop(fake_colab, monkeypatch):
    monkeypatch.setenv("FAKE_COLAB_NEW_FAIL", "1")
    with pytest.raises(C.ColabError, match="no GPU available"):
        with C.Session(get_platform("colab_t4"), "bia-nogpu"):
            pass
    assert not any(c.startswith("stop") for c in fake_colab.read_text().splitlines())


def test_sh_reports_remote_failure(fake_colab):
    s = C.Session(get_platform("colab_t4"), "bia-sh")
    assert s.sh("echo fine", quiet=True) == "fine"
    with pytest.raises(C.ColabError, match="remote command failed"):
        s.sh("exit 4", quiet=True)
    # pipefail: a failure before a pipe is not hidden by `| tail`
    with pytest.raises(C.ColabError):
        s.sh("false | tail -1", quiet=True)
    # the CLI's default 30 s no-output limit would kill a silent pixi install
    execs = [c for c in fake_colab.read_text().splitlines() if c.startswith("exec")]
    assert execs and all(f"--timeout {C.EXEC_SILENCE_S}" in c for c in execs)


def test_missing_cli_has_install_hint(monkeypatch):
    monkeypatch.setattr(C.shutil, "which", lambda _: None)
    with pytest.raises(C.ColabError, match="uv tool install --with keyrings.alt"):
        C.usage()


def test_colab_platforms_validate():
    for name in ("colab_t4", "colab_l4", "colab_a100", "colab_h100", "colab_g4"):
        p = get_platform(name)
        assert p.validate() == [], name
        assert p.tier == "cloud" and p.transport == "colab"
    assert get_platform("colab_g4").pixi_env == "cuda13"     # Blackwell needs the CUDA 13 build


def test_bad_colab_gpu_is_rejected():
    p = get_platform("colab_t4")
    p.colab = {"gpu": "V100"}
    assert any("colab.gpu" in e for e in p.validate())


def test_run_refuses_without_yes(fake_colab):
    from bench.__main__ import main

    with pytest.raises(SystemExit, match="--yes"):
        main(["run", "colab_t4", "--suite", "smoke"])
    assert fake_colab.read_text() == ""          # nothing was started


def test_cli_uses_file_token_store(monkeypatch):
    seen = {}
    monkeypatch.setattr(C, "_cli", lambda: "colab")
    monkeypatch.delenv("PYTHON_KEYRING_BACKEND", raising=False)
    monkeypatch.setattr(C.subprocess, "run", lambda *a, **k: seen.update(k["env"]))
    C._colab("usage")
    assert seen["PYTHON_KEYRING_BACKEND"] == C.KEYRING_BACKEND
    monkeypatch.setenv("PYTHON_KEYRING_BACKEND", "custom.Backend")
    C._colab("usage")
    assert seen["PYTHON_KEYRING_BACKEND"] == "custom.Backend"


def test_usage_never_waits_for_a_sign_in(monkeypatch):
    prompt = subprocess.CompletedProcess([], 0, "visit URL\nEnter the authorization code: ", "")
    monkeypatch.setattr(C, "_colab", lambda *a, **k: prompt)
    with pytest.raises(C.ColabError, match="bench setup colab_"):
        C.usage()


def test_background_launch_returns_at_once(fake_colab):
    # T4 run 2026-12-22: `a && b && nohup x > log &` backgrounded the whole list, whose subshell
    # held the exec's output pipe until the jobs ended. The launch form must return at once.
    import time as _t
    s = C.Session(get_platform("colab_t4"), "bia-bg")
    t0 = _t.time()
    s.sh("true && { setsid nohup sleep 20 > /dev/null 2>&1 < /dev/null & }", quiet=True)
    assert _t.time() - t0 < 10


def test_no_answer_from_colab_still_warns_about_leftover_machines(monkeypatch, capsys):
    import subprocess

    from bench import colab as C
    from bench.platforms import load_platforms

    def fake(*args, **kw):
        if args[0] == "new":
            raise subprocess.TimeoutExpired(args, 900)
        return subprocess.CompletedProcess(args, 0, "one unnamed machine", "")

    monkeypatch.setattr(C, "_colab", fake)
    with pytest.raises(C.ColabError, match="colab new failed"):
        C.Session(load_platforms()["colab_tpu_v5e"], "x").__enter__()
    assert "one unnamed machine" in capsys.readouterr().err


def _polled_run(monkeypatch, answers):
    """C.run with a scripted machine: `answers` are the replies to the polls, an exception = dropout."""
    p, rid = get_platform("colab_tpu_v5e"), "test_polled_run"
    fetched, replies = [], iter(answers)

    def sh(self, cmd, **kw):
        if "ALL_DONE" not in cmd:
            return ""
        a = next(replies)
        if isinstance(a, Exception):
            raise a
        return a

    def download(self, remote, local):
        fetched.append(remote)
        with tarfile.open(local, "w:gz"):
            pass

    monkeypatch.setattr(C, "POLL_S", 0)
    monkeypatch.setattr(C, "MAX_LOST_POLLS", 3)
    monkeypatch.setattr(C, "_colab", lambda *a, **k: subprocess.CompletedProcess(a, 0, "", ""))
    monkeypatch.setattr(C.Session, "sh", sh)
    monkeypatch.setattr(C.Session, "download", download)
    d = ROOT / "runs" / p.name / rid
    d.mkdir(parents=True, exist_ok=True)
    try:
        C.run(p, rid, [], "/content/bia_benchmarking", "/content/cache", budget_s=60)
    finally:
        (d / "run_all.sh").unlink()
        d.rmdir()
    return fetched


def test_dropped_polls_do_not_end_the_run_and_every_step_is_saved(monkeypatch):
    lost = C.ColabError("Connection was lost.")
    assert len(_polled_run(monkeypatch, [lost, "a\tstep1", lost, lost, "b\tstep2", "ALL_DONE"])) == 3


def test_a_machine_that_stays_away_ends_the_run(monkeypatch):
    with pytest.raises(C.ColabError, match="lost the machine"):
        _polled_run(monkeypatch, ["a\tstep1"] + [C.ColabError("Connection was lost.")] * 3)
