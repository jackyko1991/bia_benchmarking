# BIA Benchmark — Technical Notes

Sections 1–3 describe the original GH200 vs A100 study on BMRC (torch 2.6). Section 4 covers
the multi-platform runner.

## 1. Benchmark Methodology

### Hardware

| Platform | GPU | VRAM | Architecture | SLURM partition |
|---|---|---|---|---|
| GH200 | NVIDIA GH200 144G HBM3e | 144 GB | aarch64 (ARM Neoverse V2) | `gpu_gh200_144gb` |
| A100 80GB | NVIDIA A100 80GB PCIe | 80 GB | x86_64 | `gpu_a100_80gb` |

Both platforms: CUDA 12.6, PyTorch 2.6.0+cu126, SLURM cluster (BMRC).

### Models

| Model | Task | Architecture | Input shape |
|---|---|---|---|
| Cellpose (cpsam) | Cell segmentation | ViT-H + SAM decoder | 512×512 RGB |
| StarDist | Nucleus detection | UNet + prob/dist dual head (32 rays) | 256×256 |
| Noise2Void | Self-supervised denoising | 2D UNet (blind-spot) | 64×64 patches |
| PlantSeg | 3D plant cell segmentation | 3D UNet (GroupNorm) | 64×256×256 volumes |

### Benchmark types

**Batch-size scaling (single GPU):** Batch size swept geometrically (1→256 for 2D models, 1→32 for PlantSeg 3D). Each point: 3 warmup iterations then N timed iterations. Metric: throughput (images or volumes per second). OOM stops the sweep.

**GPU-count scaling (1 vs 2 GPUs):** Fixed batch size chosen to saturate a single GPU. Multi-GPU via PyTorch DDP (`torchrun --nproc_per_node=N`); each rank processes `batch_size / N` items. Metric: aggregate throughput across all ranks.

### Data

Synthetic datasets generated on the head node (compute nodes have no internet access):
- **2D fluorescence** (`data/download_datasets.py`): 500 × 512×512 uint8 images, Poisson noise + circular blobs simulating cell nuclei.
- **3D volumes**: 30 × 64×256×256 float32 volumes, Gaussian noise + spherical inclusions simulating plant cells.

Model weights: Cellpose `cpsam` (1.2 GB) pre-cached at `~/.cellpose/models/cpsam`; StarDist, N2V, PlantSeg use randomly-initialised weights (throughput benchmark, not accuracy).

### Timing (legacy runs)

*The current timing method (adaptive warmup, per-iteration device events, `mem_metric`, energy)
is described in the README. Legacy `gpu_scale` numbers also timed host-side NumPy batch generation
(StarDist 1-GPU: 307 img/s `gpu_scale` vs ~3000 img/s `batch_scale` on GH200) and are not comparable.*

`BenchmarkTimer` (see `benchmarks/common/gpu_utils.py`):
1. `torch.cuda.synchronize()` before start
2. Wall-clock time via `time.perf_counter()`
3. `torch.cuda.reset_peak_memory_stats()` before, `torch.cuda.max_memory_allocated()` after
4. Throughput = `batch_size × n_iters / elapsed_seconds`

Results written to CSV at `results/{hardware}/{model}/{batch,gpu}_scale_{mode}.csv`.

---

## 2. x86 → aarch64 (GH200) Porting Pitfalls

### 2.1 Python environment manager binary incompatibility

**Problem:** BMRC shares `$HOME` between x86 login nodes and aarch64 GH200 compute nodes. A pixi
(or conda/mambaforge) binary installed from an x86 login node is an x86 ELF, so on GH200 it fails
with `Exec format error`; an x86 conda `python` on `PATH` also shadows the env's interpreter.

**Fix (current):**
- [`envs/pixi.sh`](../envs/pixi.sh) is used instead of `pixi` everywhere. It keeps one pixi binary
  per OS/arch in `~/.pixi/bin-<os>-<arch>/pixi` (downloaded from the official release on first use
  on a node with internet), strips mambaforge/miniforge/miniconda/anaconda and `~/.pixi/bin` from
  `PATH`, and with `BENCH_CACHE_ROOT` set puts all caches and `TMPDIR` on scratch.
- BMRC GH200 (`env.install: pack` in `config/platforms/bmrc_gh200.yaml`): there is no aarch64
  login node and the compute nodes are offline, so `bench setup bmrc_gh200` runs
  `pixi-pack -e cuda -p linux-aarch64 --create-executable` on the x86 login node. The job script
  unpacks the self-extracting pack once into `$BENCH_CACHE_ROOT/envs/cuda-aarch64/` and sources its
  `activate.sh`. The result is the same locked `cuda` environment (torch 2.14.1, cellpose 4.1.1) as on every other platform.

**Previous workaround (superseded):** a separate `uv venv` on the system Python 3.13 module with the
aarch64 `uv` binary, wheels pre-downloaded per §2.2. It gave GH200 a different Python and package set
from the A100 runs and is no longer used.

### 2.2 Wheel platform tags — must match cp313 + aarch64

**Problem:** Head node is Python 3.11 / x86. Pre-downloading wheels without explicit platform flags fetches x86 cp311 wheels that won't install on GH200.

**Fix:** Always specify both platform and Python version when downloading for offline use:
```bash
pip download \
  --platform manylinux_2_17_aarch64 --platform linux_aarch64 \
  --python-version 313 --implementation cp --only-binary :all: \
  --no-deps --dest $WHEEL_DIR \
  <package>
```

### 2.3 Packages with no aarch64 binary wheel

Some packages must be built from source on the compute node:

- **`fill-voids`**: no aarch64 binary on PyPI. Solution: load GCC module and use `uv pip install --no-binary fill-voids fill-voids`.
- **`ncolor` 2.x**: x86 only. Fallback: use ncolor 1.x (pure Python).

### 2.4 TensorFlow has no aarch64 wheels

StarDist 0.9.x depends on TensorFlow, which has no aarch64 PyPI distribution.

**Fix:** Replaced StarDist's TF model with a pure PyTorch reimplementation (`benchmarks/stardist/stardist_torch.py`): UNet encoder → dual prediction heads (probability + 32-ray distance map). Purely for throughput benchmarking; does not reproduce StarDist's exact inference logic.

### 2.5 Cellpose v4 API changes

Cellpose 4.0+ removed the `Cellpose` wrapper class and the `model_type` argument.

| Old (≤3.x) | New (4.x) |
|---|---|
| `cp_models.Cellpose(gpu=True, model_type="cyto3")` | `cp_models.CellposeModel(gpu=True)` |
| `model.eval(imgs, channels=[0,0], ...)` | `model.eval(imgs, ...)` (channels optional) |

Default model is now `cpsam` (ViT-H + SAM decoder, 1.2 GB), replacing the UNet-based `cyto3`. This is architecturally very different — expect ~7 img/s instead of ~100+ img/s for the same images.

### 2.6 torchrun port conflicts on shared nodes

**Problem:** Multiple `torchrun` jobs dispatched to the same GH200 node all attempt to bind to the default rendezvous port 29500, causing `RuntimeError: address already in use`.

**Fix:** Derive a unique port per SLURM job:
```bash
export MASTER_PORT=$((29500 + SLURM_JOB_ID % 1000))
```
Add this to the SLURM `--wrap` header before calling `torchrun`.

### 2.7 GLIBCXX_3.4.29 missing on RHEL8 head node

The pixi/conda environment ships newer glibc-dependent libraries, but the system `/lib64/libstdc++.so.6` on RHEL8 head nodes is too old.

**Fix:** Add `libstdcxx-ng = ">=12"` to pixi dependencies (installs a newer `libstdc++.so.6` inside the conda env), and export it via:
```toml
[activation]
env = { LD_LIBRARY_PATH = "$CONDA_PREFIX/lib:$LD_LIBRARY_PATH" }
```

### 2.8 GPU scale scripts missing `--n-gpus` argument (legacy)

*Historical: the per-model `gpu_scale.py` / `batch_scale.py` scripts and `slurm/` submit scripts were
replaced by `benchmarks/sweep.py` + `benchmarks/workloads.py` and the `bench` runner.*

The SLURM submission scripts pass `--n-gpus N` to all `gpu_scale.py` scripts, but only `cellpose/gpu_scale.py` originally declared this argument. The others infer world size from `WORLD_SIZE` env var but rejected the unknown flag.

**Fix:** Add `parser.add_argument("--n-gpus", type=int, default=1)` to all `gpu_scale.py` argument parsers.

---

## 3. Key Results Summary (GH200 vs A100 80GB, 1 GPU) — legacy (torch 2.6, BMRC)

| Model | Task | GH200 | A100 80GB | Speedup |
|---|---|---|---|---|
| Cellpose (cpsam) | Inference | ~7.0 img/s | ~4.8 img/s | **1.5×** |
| StarDist | Inference (peak) | 3062 img/s | 1366 img/s | **2.2×** |
| Noise2Void | Training | 2484 img/s | 1123 img/s | **2.2×** |
| PlantSeg 3D | Training | ~4.1 vol/s | 2.2 vol/s | **1.9×** |

GH200 2-GPU scaling is near-linear for all models (1.7–2.0× over 1-GPU baseline).

The GH200's 144 GB HBM3e also removes the memory cliff that limits A100 80GB for large 3D models (PlantSeg at batch=8 consumes 68 GB on A100 — leaving almost no headroom).

---

## 4. Multi-platform notes

### 4.1 ROCm (Zenith MI355X gfx950; later Strix Halo gfx1151)

- **API:** ROCm builds of PyTorch expose the GPU through the `torch.cuda` API (`device("cuda:N")`,
  `torch.cuda.synchronize`, events, `max_memory_allocated`). `benchmarks/common/device.py` reports
  backend `rocm` when `torch.version.hip` is set; preflight fails if a ROCm platform comes up as `cuda` or `cpu`.
- **Distributed:** RCCL is used through the `nccl` process-group backend name; `NCCL_*` env vars
  (e.g. `NCCL_DEBUG=WARN` in `zenith_mi355x.yaml`) apply to RCCL. Scale jobs run a `--dist` preflight
  (all_reduce across all ranks) before any timed step. Cluster-specific RCCL/HSA variables go in `env.vars`.
- **MIOpen:** kernel search (`cudnn.benchmark` maps to MIOpen find mode) is slow on first use of a
  shape, so Zenith uses warmup min/max 5/30. `MIOPEN_USER_DB_PATH` and `MIOPEN_CUSTOM_CACHE_DIR` point to
  `$BENCH_CACHE_ROOT/miopen` so the perf db survives between jobs and never lands in `$HOME`.
- **OOM text:** ROCm raises `torch.OutOfMemoryError` with a "HIP out of memory" message; the classifier
  checks the exception type first and also matches `HIP out of memory` / `hipErrorOutOfMemory`.
  "no kernel image", "invalid device function" and `hipErrorNoBinaryForGpu` mean the wheel has no code
  for this GPU arch and are reported as `unsupported_op`.
- **Strix Halo:** check that `gfx1151` is in `torch.cuda.get_arch_list()` of the ROCm 7.2 wheel;
  otherwise `HSA_OVERRIDE_GFX_VERSION` is needed (record it in `env.vars` so it appears in `env.json`).
- **Energy:** `amdsmi_get_energy_count` (accumulator × resolution); fallback is polled socket power.

### 4.2 Apple MPS (Mac Studio, MacBook Pro — reserved)

- Memory is reported as `driver_alloc`: the peak of `torch.mps.driver_allocated_memory()` polled every
  20 ms. It includes everything Metal allocated for the process and is not comparable with CUDA's
  `allocator_peak`. Total memory is `torch.mps.recommended_max_memory()`.
- No energy counter is read (`energy_method=none`); use `powermetrics` separately if needed.
- Unsupported MPS operators raise `NotImplementedError` ("not currently implemented for the MPS device")
  and are recorded as `unsupported_op`; `PYTORCH_ENABLE_MPS_FALLBACK` is not set, so there is no silent CPU fallback.
- **TODO:** the `mps` pixi env resolves `opencv` (a Cellpose dependency) as an sdist on osx-arm64;
  it must be pinned to a wheel (or `opencv-python-headless`) before the first Mac run.

### 4.3 Unified and coherent memory

- **GH200 (`coherent`):** the GPU can address host LPDDR5X over NVLink-C2C. `allocator_peak` counts only
  device allocations made through PyTorch; it does not show oversubscription into host memory. BMRC GH200
  (144 GB HBM3e) and Isambard-AI GH200 (HBM3 variant) differ in memory size and power limits — check
  `sysinfo.json` before comparing them.
- **DGX Spark, Strix Halo, Mac (`unified`):** one memory pool is shared by CPU and GPU, so "GPU memory"
  totals are the OS/driver budget, not dedicated VRAM, and OOM points depend on what else runs on the machine.
  Report which `mem_metric` was used whenever showing memory or throughput-per-GB, and do not mix
  `allocator_peak` and `driver_alloc` on one axis without labelling it.
