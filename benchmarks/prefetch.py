"""Download every pretrained workload's weights into the cache (run on a login node).

Compute nodes can be offline (BMRC), so `bench setup` builds each pretrained model once on
the CPU here. Cache locations come from CELLPOSE_LOCAL_MODELS_PATH, MICROSAM_CACHEDIR and
INSTANSEG_BIOIMAGEIO_PATH (set by envs/pixi.sh and the job scripts).
"""

from __future__ import annotations

import torch

from benchmarks import workloads

PRETRAINED = ("cellpose", "microsam2", "instanseg")   # microsam2_3d shares microsam2's weights


def main() -> None:
    cpu = torch.device("cpu")
    for name in PRETRAINED:
        w = workloads.get(name)
        w.setup(cpu, "infer")
        print(f"weights ok: {name}", flush=True)
        del w


if __name__ == "__main__":
    main()
