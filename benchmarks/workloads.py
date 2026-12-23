"""Workload registry: one class per BIA model.

Each workload separates three things so every platform measures the same work:
  setup(device, mode, ddp)  build model / optimiser once
  prepare(batch_size)       build all inputs + targets ON THE DEVICE (not timed)
  step(state)               one timed iteration

Step semantics match the original per-model batch_scale.py scripts exactly, so new numbers
are comparable to the existing BMRC baselines. (The old gpu_scale.py scripts regenerated
inputs on the host inside the timed loop; that is no longer done.)
"""

from __future__ import annotations

from contextlib import contextmanager
from typing import Any, Dict, Type

import numpy as np
import torch
import torch.optim as optim


class Workload:
    name: str = ""
    unit: str = "img"
    modes = ("infer",)
    default_batch_sizes = (1, 2, 4, 8, 16, 32, 64, 128, 256)
    default_n_iters = 10
    scale_batch_size = 64          # global batch for the GPU-count scaling suite

    def __init__(self):
        self.device = None
        self.mode = "infer"
        self.model = None
        self.optimizer = None

    @property
    def shape_str(self) -> str:
        return "x".join(str(d) for d in self.shape)

    def setup(self, device: torch.device, mode: str, ddp: bool = False) -> None:
        raise NotImplementedError

    def prepare(self, batch_size: int, seed: int = 0) -> Any:
        raise NotImplementedError

    def step(self, state: Any) -> Any:
        """One iteration. Return the output (or loss): on XLA a result nobody holds is never
        computed, so the timing loop keeps it alive until the step's sync."""
        raise NotImplementedError

    # helpers
    def _wrap_ddp(self, ddp: bool):
        if ddp:
            from torch.nn.parallel import DistributedDataParallel as DDP

            ids = [self.device.index] if self.device.type == "cuda" else None
            self.model = DDP(self.model, device_ids=ids)

    def _fwd_bwd(self, loss_fn):
        self.optimizer.zero_grad()
        loss = loss_fn()
        loss.backward()
        self.optimizer.step()
        return loss


# ─────────────────────────────────────────────────────────────────────────────


class Cellpose(Workload):
    name = "cellpose"
    shape = (512, 512)
    modes = ("infer",)
    scale_batch_size = 64

    def setup(self, device, mode, ddp=False):
        from cellpose import models as cp_models

        self.device, self.mode = device, mode
        use_gpu = device.type in ("cuda", "mps", "xla")
        with _cpu_torch_load(device):
            self.model = cp_models.CellposeModel(gpu=use_gpu, device=device if use_gpu else None)
        if device.type == "xla":
            # cellpose picks devices itself; never time a silent CPU fallback as a TPU result
            on = {p.device.type for p in self.model.net.parameters()}
            if on != {"xla"}:
                raise NotImplementedError(f"cellpose placed its network on {sorted(on)}, not the XLA device")

    def prepare(self, batch_size, seed=0):
        rng = np.random.default_rng(seed)
        h, w = self.shape
        imgs = []
        for _ in range(batch_size):
            img = rng.poisson(10.0, (h, w, 3)).astype(np.float32)
            for _ in range(30):
                cy, cx = rng.integers(20, h - 20), rng.integers(20, w - 20)
                r = rng.integers(8, 20)
                yy, xx = np.ogrid[:h, :w]
                img[(yy - cy) ** 2 + (xx - cx) ** 2 < r ** 2, 0] += rng.uniform(80, 200)
            imgs.append(np.clip(img, 0, 255).astype(np.uint8))
        # One (N, H, W, C) array, not a list: Cellpose loops over a list one image at a time, and
        # its batch_size then only counts the ~9 tiles of one 512² image (GPU memory capped at
        # ~1.7 GB on a GH200 whatever the batch). A stacked array is tiled as a whole, so a
        # tile batch of TILES_PER_IMG × N puts all N images on the GPU in one forward pass.
        return {"imgs": np.stack(imgs), "bs": batch_size}

    TILES_PER_IMG = 9   # 512² at diameter 30 → 3×3 tiles of 256² with 10% overlap

    def step(self, s):
        # Host pre/post-processing (normalisation, mask dynamics) is part of a real call and is timed.
        self.model.eval(s["imgs"], diameter=30,  # [N,H,W,C] batch: no channel/z axis args
                        batch_size=self.TILES_PER_IMG * s["bs"])


class StarDist(Workload):
    name = "stardist"
    shape = (256, 256)
    modes = ("infer", "train")
    scale_batch_size = 64

    def setup(self, device, mode, ddp=False):
        from benchmarks.stardist.stardist_torch import StarDistTorch

        self.device, self.mode = device, mode
        self.model = StarDistTorch(features=(32, 64, 128, 256)).to(device)
        self.model.train() if mode == "train" else self.model.eval()
        self._wrap_ddp(ddp and mode == "train")
        self.optimizer = optim.Adam(self.model.parameters(), lr=1e-4)

    def prepare(self, bs, seed=0):
        from benchmarks.stardist.stardist_torch import StarDistTorch

        rng = np.random.default_rng(seed)
        x = torch.from_numpy(rng.poisson(10.0, (bs, 1, *self.shape)).astype(np.float32) / 255.0)
        s = {"x": x.to(self.device)}
        if self.mode == "train":
            d = self.device
            s["prob_t"] = torch.zeros(bs, 1, *self.shape, device=d)
            s["dist_t"] = torch.ones(bs, StarDistTorch.N_RAYS, *self.shape, device=d) * 5.0
            s["mask"] = (torch.rand(bs, 1, *self.shape, device=d) > 0.9).float()
        return s

    def step(self, s):
        if self.mode == "train":
            from benchmarks.stardist.stardist_torch import stardist_loss

            def loss():
                prob, dist = self.model(s["x"])
                return stardist_loss(prob, dist, s["prob_t"], s["dist_t"], s["mask"])

            return self._fwd_bwd(loss)
        with torch.no_grad():
            return self.model(s["x"])


class Noise2Void(Workload):
    name = "noise2void"
    shape = (64, 64)
    modes = ("train", "infer")
    default_batch_sizes = (1, 2, 4, 8, 16, 32, 64, 128, 256, 512, 1024)
    scale_batch_size = 256

    def setup(self, device, mode, ddp=False):
        from benchmarks.noise2void.n2v_model import N2VUNet

        self.device, self.mode = device, mode
        self.model = N2VUNet(features=(32, 64, 128, 256)).to(device)
        self.model.train() if mode == "train" else self.model.eval()
        self._wrap_ddp(ddp and mode == "train")
        self.optimizer = optim.Adam(self.model.parameters(), lr=1e-4)

    def prepare(self, bs, seed=0):
        rng = np.random.default_rng(seed)
        p = rng.poisson(10.0, (bs, 1, *self.shape)).astype(np.float32) / 255.0
        return {"x": torch.from_numpy(p).to(self.device)}

    def step(self, s):
        if self.mode == "train":
            from benchmarks.noise2void.n2v_model import make_n2v_batch, n2v_loss

            # Blind-spot masking is part of every N2V training step (as in the original).
            corrupted, target, mask = make_n2v_batch(s["x"])
            return self._fwd_bwd(lambda: n2v_loss(self.model(corrupted), target, mask))
        with torch.no_grad():
            return self.model(s["x"])


class PlantSeg(Workload):
    name = "plantseg"
    unit = "vol"
    shape = (64, 256, 256)
    modes = ("train", "infer")
    default_batch_sizes = (1, 2, 4, 8, 16, 32)
    default_n_iters = 5
    scale_batch_size = 8

    def setup(self, device, mode, ddp=False):
        from benchmarks.plantseg.unet3d import PlantSegUNet3D

        self.device, self.mode = device, mode
        self.model = PlantSegUNet3D(features=(32, 64, 128, 256)).to(device)
        self.model.train() if mode == "train" else self.model.eval()
        self._wrap_ddp(ddp and mode == "train")
        self.optimizer = optim.Adam(self.model.parameters(), lr=1e-4)
        self.criterion = torch.nn.CrossEntropyLoss()

    def prepare(self, bs, seed=0):
        rng = np.random.default_rng(seed)
        v = rng.poisson(10.0, (bs, 1, *self.shape)).astype(np.float32) / 255.0
        s = {"x": torch.from_numpy(v).to(self.device)}
        if self.mode == "train":
            s["t"] = torch.zeros(bs, *self.shape, dtype=torch.long, device=self.device)
        return s

    def step(self, s):
        if self.mode == "train":
            return self._fwd_bwd(lambda: self.criterion(self.model(s["x"]), s["t"]))
        with torch.no_grad():
            return self.model(s["x"])


@contextmanager
def _cpu_torch_load(device):
    """On XLA, model libraries' torch.load(map_location=<xla device>) fails ("don't know how to
    restore data location"): load checkpoints on the CPU; load_state_dict then copies to XLA."""
    if device.type != "xla":
        yield
        return
    orig = torch.load

    def _load(*a, **k):
        k["map_location"] = "cpu"
        return orig(*a, **k)

    torch.load = _load
    try:
        yield
    finally:
        torch.load = orig


def _blobs(rng, n, c, h, w, n_obj=30):
    """Synthetic fluorescence-like images in [0, 1]: Poisson background + bright discs."""
    x = rng.poisson(10.0, (n, c, h, w)).astype(np.float32)
    yy, xx = np.ogrid[:h, :w]
    for i in range(n):
        for _ in range(n_obj):
            cy, cx, r = rng.integers(20, h - 20), rng.integers(20, w - 20), rng.integers(8, 20)
            x[i, :, (yy - cy) ** 2 + (xx - cx) ** 2 < r ** 2] += rng.uniform(80, 200)
    return np.clip(x, 0, 255) / 255.0


class MicroSAM2(Workload):
    """μSAM2 (micro-sam 2.x) automatic instance segmentation network: SAM2 Hiera encoder +
    UniSAM2 decoder, batched, in micro-sam's own inference precision (bf16 on Ampere+/MI300+,
    fp16 on Turing and MPS). The flow/watershed post-processing on the predicted maps runs on
    the CPU per image and is not timed, as for StarDist (network throughput)."""

    name = "microsam2"
    shape = (512, 512)
    modes = ("infer",)
    model_type = "hvit_t_cells"     # micro-sam's default model (DEFAULT_MODEL)
    scale_batch_size = 64

    def setup(self, device, mode, ddp=False):
        from micro_sam.v2.instance_segmentation import get_decoder
        from micro_sam.v2.util import autocast

        self.device, self.mode = device, mode
        if device.type == "xla":   # micro-sam only accepts cpu/cuda/mps names: build on CPU, move
            with _cpu_torch_load(device):
                self.model = get_decoder(self.model_type, device="cpu").to(device).eval()
        else:
            self.model = get_decoder(self.model_type, device=device).eval()
        # micro-sam's autocast picks bf16/fp16 for CUDA and MPS; TPUs run bf16 natively
        self._autocast = autocast if device.type != "xla" else (
            lambda d: torch.autocast("xla", dtype=torch.bfloat16))

    def _input(self, rng, bs):
        x = _blobs(rng, bs, 1, *self.shape[-2:])                       # (B, 1, Y, X)
        return np.repeat(x, 3, axis=1)[:, :, None]                    # (B, 3, Z=1, Y, X)

    def prepare(self, bs, seed=0):
        x = self._input(np.random.default_rng(seed), bs)
        return {"x": torch.from_numpy(np.ascontiguousarray(x)).to(self.device)}

    def step(self, s):
        with torch.no_grad(), self._autocast(self.device):
            return self.model(s["x"])


class MicroSAM2_3D(MicroSAM2):
    """μSAM2 joint 3D segmentation of a volume: every z-slice through the SAM2 encoder, then the
    UniSAM2 3D decoder (depth pooling across the stack). Batch = number of volumes."""

    name = "microsam2_3d"
    unit = "vol"
    shape = (32, 512, 512)
    default_batch_sizes = (1, 2, 4, 8, 16, 32)
    default_n_iters = 5
    scale_batch_size = 8

    def _input(self, rng, bs):
        z, y, x = self.shape
        v = _blobs(rng, bs * z, 1, y, x).reshape(bs, z, y, x)         # (B, Z, Y, X)
        return np.repeat(v[:, None], 3, axis=1)                       # (B, 3, Z, Y, X)


class InstanSeg(Workload):
    """InstanSeg fluorescence nuclei + cells model: the full pipeline (percentile normalisation,
    network, instance extraction) runs on the device for the whole batch, so all of it is timed."""

    name = "instanseg"
    shape = (512, 512)
    modes = ("infer",)
    model_type = "fluorescence_nuclei_and_cells"
    channels = 2                    # nuclear + membrane/cytoplasm channel
    scale_batch_size = 64

    def setup(self, device, mode, ddp=False):
        from instanseg import InstanSeg as _InstanSeg

        self.device, self.mode = device, mode
        if device.type == "xla":   # instanseg only accepts cpu/cuda/mps names: build on CPU, move
            self.runner = _InstanSeg(self.model_type, device="cpu", verbosity=0)
            try:
                self.runner.instanseg = self.runner.instanseg.to(device)
            except AssertionError as e:   # raised inside torch.jit's .to(): TorchScript has no XLA
                raise NotImplementedError("InstanSeg's TorchScript model cannot be moved to XLA") from e
            self.runner.inference_device = device
        else:
            self.runner = _InstanSeg(self.model_type, device=str(device), verbosity=0)
        self.model = self.runner.instanseg
        self.pixel_size = float(self.model.pixel_size)   # inputs are at the model's pixel size
        self._target = torch.tensor([1, 1])              # nuclei and cells ("all_outputs")

    def prepare(self, bs, seed=0):
        x = _blobs(np.random.default_rng(seed), bs, self.channels, *self.shape)
        return {"x": torch.from_numpy(x).to(self.device)}

    def step(self, s):
        # = InstanSeg.eval_small_image (which takes one image at a time) for a whole batch:
        # per-image percentile normalisation, then the TorchScript model under CUDA autocast.
        from instanseg.utils.utils import percentile_normalize

        with torch.no_grad():
            x = torch.stack([percentile_normalize(i) for i in s["x"]])
            with torch.autocast(self.device.type, enabled=self.device.type == "cuda"):
                return self.model(x, target_segmentation=self._target)


WORKLOADS: Dict[str, Type[Workload]] = {
    w.name: w for w in (Cellpose, StarDist, Noise2Void, PlantSeg, MicroSAM2, MicroSAM2_3D, InstanSeg)
}


def get(name: str) -> Workload:
    try:
        return WORKLOADS[name]()
    except KeyError:
        raise SystemExit(f"unknown model '{name}'; choose from {sorted(WORKLOADS)}")
