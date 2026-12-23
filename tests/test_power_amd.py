"""The AMD energy reader must read the GPU torch uses, not GPU 0 of a shared node."""
from types import SimpleNamespace

import pytest
import torch

from benchmarks.common.power import _AmdSmi


def _reader(monkeypatch, bdfs, pci):
    monkeypatch.setattr(torch.cuda, "get_device_properties", lambda i: SimpleNamespace(
        pci_domain_id=pci[0], pci_bus_id=pci[1], pci_device_id=pci[2]))
    r = _AmdSmi.__new__(_AmdSmi)
    r.a = SimpleNamespace(amdsmi_get_processor_handles=lambda: list(range(len(bdfs))),
                          amdsmi_get_gpu_device_bdf=lambda h: bdfs[h])
    return r


def test_matches_allocated_gpu(monkeypatch):
    r = _reader(monkeypatch, ["0000:05:00.0", "0000:a6:00.0", "0001:a6:00.0"], (0, 0xA6, 0))
    assert r._handle(0) == 1


def test_no_match_is_an_error_not_a_guess(monkeypatch):
    r = _reader(monkeypatch, ["0000:05:00.0", "0000:06:00.0"], (0, 0xA6, 0))
    with pytest.raises(RuntimeError, match="no amdsmi device"):
        r._handle(0)
