"""Preflight: a model that does not fit at batch 1 is reported, not a job failure."""

import torch

from benchmarks import preflight as PF
from benchmarks import workloads


class _Huge:
    shape_str = "huge"

    def setup(self, device, mode):
        pass

    def prepare(self, bs):
        return {}

    def step(self, s):
        raise torch.OutOfMemoryError("CUDA out of memory. Tried to allocate 8.00 GiB")


class _Broken(_Huge):
    def step(self, s):
        # an unclassified error (not oom / unsupported_op) must still fail the preflight
        raise RuntimeError("illegal memory access was encountered")


def test_oom_is_not_a_failure_but_other_errors_are(monkeypatch, capsys):
    table = {"huge": _Huge, "broken": _Broken}
    monkeypatch.setattr(workloads, "get", lambda n: table[n]())
    monkeypatch.setattr(PF, "FAILS", [])
    rc = PF.main(["--expect-backend", PF.dev.device_info()["backend"], "--min-speedup", "0",
                  "--models", "huge,broken"])
    out = capsys.readouterr().out
    assert "PASS  model huge" in out and "OOM at batch 1" in out
    assert "FAIL  model broken" in out and rc == 1
    assert PF.FAILS == ["model broken"]
