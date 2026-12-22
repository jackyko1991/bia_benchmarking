# BIA Benchmark — Technical Notes

Technical reference for measurement methodology, backend caveats, and porting pitfalls under the current multi-platform runner (`torch 2.14.1`). Historical details for the original PyTorch 2.6 BMRC study are grouped in [Section 4](#4-legacy-bmrc-study-pytorch-26-gh200-vs-a100-80-gb).

**Contents:** [1. Measurement Methodology](#1-measurement-methodology) · [2. Platform & Backend Notes](#2-platform--backend-notes) · [3. Model & Cluster Porting Pitfalls](#3-model--cluster-porting-pitfalls) · [4. Legacy BMRC Study](#4-legacy-bmrc-study-pytorch-26-gh200-vs-a100-80-gb)

---

## 1. Measurement Methodology

### Workload lifecycle

Each model in [benchmarks/workloads.py](../benchmarks/workloads.py) separates three phases so every platform measures the same work:
1. `setup(device, mode, ddp)` — build model and optimizer once (with optional DDP wrapping).
2. `prepare(batch_size)` — generate synthetic inputs and targets **on the device** (untimed).
3. `step(state)` — run one timed iteration.

**Exception:** Cellpose keeps host pre/post-processing inside `step()` because it is part of a real `model.eval()` call.

### Pinned software stack

Every benchmark environment in [pixi.toml](../pixi.toml) pins **PyTorch `2.14.1`** and **Cellpose `4.1.1`**:

| Pixi env | Runtime | Platforms |
|---|---|---|
| `cuda` | CUDA 12.6 wheels | `linux-64`, `linux-aarch64` (BMRC, Isambard-AI, `kirpc*`) |
| `cuda13` | CUDA 13.0 wheels | `linux-aarch64`, `linux-64` (DGX Spark `sm_121`) |
| `rocm` | ROCm 7.2 wheels | `linux-64` (Zenith MI355X `gfx950`, later Strix Halo) |
| `mps` | PyTorch MPS | `osx-arm64` (macOS ≥ 14.0, Mac Studio / MacBook Pro) |

Exact installed versions and relevant environment variables are recorded per run in `env.json`.

### Adaptive warmup

Single-GPU batch sweeps run at least `warmup.min` iterations, then stop once two consecutive iterations agree within 5%, capped at `warmup.max` (default `3`/`20`; Zenith raises this to `5`/`30` for MIOpen kernel search). The actual count is recorded in `warmup_iters_used`.

The `scale` suite uses a fixed warmup count (`5` in `config/benchmark_config.yaml`) so all DDP ranks stay synchronized.

### Timing and multi-GPU scaling

- **Single-GPU (`batch` suite):** `throughput = batch_size × n_iters / total_s`, where `total_s` is wall-clock time between device synchronizations before and after the loop. Per-iteration device events (CUDA/HIP, and MPS where available) recorded without extra host syncs provide `iter_time_mean_s`, `iter_time_std_s`, and CV. `cudnn.benchmark` (MIOpen autotuning on ROCm) is enabled everywhere.
- **Multi-GPU (`scale` suite):** PyTorch DDP launched via `torch.distributed.run --standalone --nproc_per_node=N`. A fixed global batch size is split evenly across ranks (`per_rank = max(1, batch_size // world)`). Aggregate throughput uses the slowest rank's wall time (`MAX` all-reduce), and reported peak memory is the max across ranks.

### Memory metrics (`mem_metric`)

| Value | Backend | What it measures |
|---|---|---|
| `allocator_peak` | CUDA, ROCm | `torch.cuda.max_memory_allocated()` — tensors only; excludes caching-allocator reserve and CUDA/HIP context |
| `driver_alloc` | MPS | Peak of `torch.mps.driver_allocated_memory()` polled every 20 ms — everything Metal allocated for the process (larger than an allocator peak) |
| `none` | CPU | Not measured |

Do **not** compare memory or throughput-per-GB across different `mem_metric` values without labelling them separately.

### Energy measurement (`energy_method`)

Energy is collected in the **single-device `batch` suite only** (when `--energy` / `energy: true` is set). It is intentionally omitted from `scale` because a time-bounded energy loop would give DDP ranks different step counts and deadlock.

Because hardware energy counters update every few hundred milliseconds, [measure_energy_per_iter](../benchmarks/common/power.py) runs a **separate ≥2 s loop** after the timed throughput loop (excluded from throughput timing) and writes `joules_per_iter × n_iters` into `energy_j`.

| Value | How it is measured | Caveats |
|---|---|---|
| `energy_counter` | In-process hardware counter delta (`nvmlDeviceGetTotalEnergyConsumption` / `amdsmi_get_energy_count`) | Preferred; no subprocess overhead |
| `avg_power_smoothed` | Fallback: driver average power polled every 100 ms × duration | Smoothed; misses short spikes — reported separately |
| `none` | Apple, CPU, or no available reader | `energy_j = NaN` |

### Failure classification (`status`)

Every point is written to the CSV immediately on completion. A non-`ok` point records `error_msg` and ends only that model's batch sweep so the job proceeds to the next model.

| Status | Meaning |
|---|---|
| `ok` | Completed cleanly |
| `oom` | `torch.OutOfMemoryError` or CUDA/HIP/MPS out-of-memory error text |
| `unsupported_op` | Op/dtype not implemented on backend, or missing GPU kernel image (`no kernel image`, `hipErrorNoBinaryForGpu`) |
| `timeout` | Per-point watchdog expired, or runner `timeout` sent `SIGTERM` when step budget ran out |
| `error` | Any other failure |

### Run artifacts and provenance

Each run stores outputs in `results/<platform>/<run_id>/`:
- `<model>/{batch,gpu}_scale_<mode>.csv` — measurements and failure records
- `sysinfo.json` — GPU memory size/type, power limit, clocks, host memory, CPU
- `env.json` — package versions and relevant environment variables
- `steps.tsv` — exit code and duration for each step
- `queue.tsv` — SLURM submit/start timestamps, partition, and node

`bench fetch` redacts device serial numbers and UUIDs from `sysinfo.json` and `env.json` before results are committed.

---

## 2. Platform & Backend Notes

### 2.1 Environments, shared `$HOME`, and offline cross-arch clusters

**Problem:** BMRC shares `$HOME` between x86 login nodes and aarch64 GH200 compute nodes. A single `~/.pixi/bin/pixi` binary installed from an x86 login node fails on GH200 with `Exec format error`, and an x86 conda `python` on `PATH` can shadow the environment's interpreter.

**Fix:**
- [envs/pixi.sh](../envs/pixi.sh) is used everywhere instead of calling `pixi` directly. It keeps one binary per OS/arch under `~/.pixi/bin-<os>-<arch>/pixi`, strips mambaforge/miniforge/miniconda/anaconda and `~/.pixi/bin` from `PATH`, and redirects all caches and `TMPDIR` under `BENCH_CACHE_ROOT`.
- `env.install: pixi` runs `pixi install --frozen -e <env>` on the login node (when login and compute nodes share architecture).
- `env.install: pack` handles offline cross-arch clusters (`bmrc_gh200`): `bench setup` builds a self-extracting `pixi-pack` executable for `linux-aarch64` on the x86 login node. Each job unpacks it once under `flock` into `$BENCH_CACHE_ROOT/envs/<env>-$(uname -m)/` and sources `activate.sh`.

### 2.2 AMD ROCm (Zenith MI355X `gfx950`; Strix Halo `gfx1151`)

- **PyTorch API:** ROCm builds expose GPUs via `torch.cuda` (`device("cuda:N")`, sync, events, `max_memory_allocated`). [benchmarks/common/device.py](../benchmarks/common/device.py) reports backend `rocm` when `torch.version.hip` is set; `preflight` fails if a ROCm platform comes up as `cuda` or `cpu`.
- **Distributed:** RCCL runs behind the `nccl` process-group backend name, so `NCCL_*` env vars apply. Scale jobs run `preflight --dist` (`all_reduce` across ranks) before any timed step.
- **MIOpen:** Kernel search (`cudnn.benchmark` → MIOpen find mode) is slow on first use of a shape, so Zenith uses `warmup: {min: 5, max: 30}`. `MIOPEN_USER_DB_PATH` and `MIOPEN_CUSTOM_CACHE_DIR` point to `$BENCH_CACHE_ROOT/miopen` so the perf DB persists between jobs without filling `$HOME`.
- **Errors:** HIP OOM raises `torch.OutOfMemoryError` or matches `HIP out of memory` / `hipErrorOutOfMemory`. `no kernel image`, `invalid device function`, and `hipErrorNoBinaryForGpu` map to `unsupported_op`.
- **Strix Halo (`gfx1151`):** Verify `gfx1151` appears in `torch.cuda.get_arch_list()` for the ROCm 7.2 wheel; otherwise set `HSA_OVERRIDE_GFX_VERSION` in `env.vars` so it is logged in `env.json`.
- **Energy:** Uses `amdsmi_get_energy_count` (`accumulator × resolution`), falling back to polled socket power.

### 2.3 Apple Silicon / MPS (reserved)

- **Memory:** Reported as `driver_alloc` (peak `torch.mps.driver_allocated_memory()` polled every 20 ms). Total budget comes from `torch.mps.recommended_max_memory()`. Do not mix directly with CUDA/ROCm `allocator_peak`.
- **Energy:** Not measured (`energy_method=none`). Use `powermetrics` separately if needed (requires root).
- **Unsupported ops:** Raise `NotImplementedError` ("not currently implemented for the MPS device") and are logged as `unsupported_op`. `PYTORCH_ENABLE_MPS_FALLBACK` is intentionally unset to prevent silent CPU fallback.
- **Open TODO:** The `mps` pixi environment resolves `opencv` (a Cellpose dependency) as an sdist on `osx-arm64`; pin it to a wheel or `opencv-python-headless` before the first Mac run.

### 2.4 Unified and coherent memory

- **GH200 (`coherent`):** The GPU can address host LPDDR5X over NVLink-C2C. `allocator_peak` counts only PyTorch device allocations and does not reveal oversubscription into host memory. BMRC GH200 (144 GB HBM3e) and Isambard-AI GH200 (HBM3 variant) differ in capacity and power limits — check `sysinfo.json` when comparing them.
- **DGX Spark, Strix Halo, Mac (`unified`):** CPU and GPU share one memory pool. Reported GPU memory totals reflect the OS/driver budget rather than dedicated VRAM, and OOM points depend on other processes running on the machine.

---

## 3. Model & Cluster Porting Pitfalls

### StarDist without TensorFlow
- **Problem:** StarDist 0.9.x depends on TensorFlow, which has no `aarch64` PyPI wheel.
- **Fix:** Pure PyTorch reimplementation in [benchmarks/stardist/stardist_torch.py](../benchmarks/stardist/stardist_torch.py) (UNet encoder + probability and 32-ray distance heads). Throughput benchmark only; does not replicate StarDist's exact inference or post-processing logic.

### Cellpose v4 API and architecture change
- **Problem:** Cellpose 4.0+ removed the `Cellpose` wrapper class and `model_type` argument, and replaced the UNet-based `cyto3` default model with `cpsam` (ViT-H + SAM decoder, 1.2 GB).
- **Fix:** Use `cp_models.CellposeModel(gpu=True)` and `model.eval(imgs, ...)` (`channels` optional). Expect much lower throughput than legacy `cyto3` (~7 img/s instead of ~100+ img/s on the same images).

### Missing `GLIBCXX_3.4.29` on RHEL8 head nodes
- **Problem:** Conda/pixi packages require a newer `libstdc++.so.6` than the system `/lib64/libstdc++.so.6` on RHEL8 login nodes.
- **Fix:** [pixi.toml](../pixi.toml) pins `libstdcxx-ng >= 12` on Linux targets and prepends `$CONDA_PREFIX/lib` to `LD_LIBRARY_PATH` in `[target.linux-*.activation]`.

### Multi-GPU `torchrun` port conflicts on shared nodes
- **Problem:** Multiple `torchrun` jobs sharing a node contend for the default rendezvous port `29500` (`address already in use`).
- **Fix:** Generated `scale` scripts invoke `python -m torch.distributed.run --standalone`, which avoids fixed-port collisions. If running `torchrun` manually on SLURM without `--standalone`, export `MASTER_PORT=$((29500 + SLURM_JOB_ID % 1000))`.

---

## 4. Legacy BMRC Study (PyTorch 2.6, GH200 vs A100 80 GB)

Historical reference for the original Snakemake runs stored in [results/gh200/](../results/gh200/) and [results/a100_80gb/](../results/a100_80gb/) (CUDA 12.6, PyTorch `2.6.0+cu126`).

### Hardware and baseline results (1 GPU)

| Platform | GPU | VRAM | Architecture | Legacy SLURM partition |
|---|---|---|---|---|
| GH200 | NVIDIA GH200 144G HBM3e | 144 GB | `aarch64` (Neoverse V2) | `gpu_gh200_144gb` (now `gpu_kir,gpu_gh200_bmrc`) |
| A100 80GB | NVIDIA A100 80GB PCIe | 80 GB | `x86_64` | `gpu_a100_80gb` |

| Model | Task | GH200 | A100 80GB | Speedup |
|---|---|---|---|---|
| Cellpose (`cpsam`) | Inference | ~7.0 img/s | ~4.8 img/s | **1.5×** |
| StarDist | Inference (peak) | 3062 img/s | 1366 img/s | **2.2×** |
| Noise2Void | Training | 2484 img/s | 1123 img/s | **2.2×** |
| PlantSeg 3D | Training | ~4.1 vol/s | 2.2 vol/s | **1.9×** |

GH200's 144 GB HBM3e removes the memory cliff seen on A100 80 GB for large 3D volumes (PlantSeg at batch size 8 used 68 GB on A100).

### Comparability with current runs

- **Single-GPU `batch_scale`:** `benchmarks/sweep.py` preserves the legacy `batch_scale` step semantics (fixed 3 warmup iterations in legacy runs vs adaptive warmup now, plus PyTorch `2.6` → `2.14.1`), so single-GPU sweeps remain broadly comparable.
- **Multi-GPU `gpu_scale`:** **Not comparable.** The legacy per-model `gpu_scale.py` scripts regenerated NumPy batches on the host *inside* the timed loop, leaving them host-bound (StarDist 1-GPU `gpu_scale` hit 307 img/s on GH200 vs ~3000 img/s in `batch_scale`). Re-run `--suite scale` on every platform, including BMRC.

### Archived setup notes (superseded)

Kept for historical context only; none of these steps are needed with the current `pixi-pack` workflow:
- **Offline `uv venv` + explicit wheel tags:** Legacy GH200 runs used a separate `uv venv` on system Python 3.13 with wheels fetched using `--platform manylinux_2_17_aarch64 --platform linux_aarch64 --python-version 313 --implementation cp --only-binary :all:`. This produced a different Python/package set than A100.
- **Packages without `aarch64` wheels:** `fill-voids` required building from source (`uv pip install --no-binary fill-voids fill-voids` with GCC); `ncolor` 2.x was x86-only, requiring fallback to pure-Python `ncolor` 1.x.
- **Pre-generated synthetic datasets:** `data/download_datasets.py` previously generated 500 × `512×512` uint8 2D images and 30 × `64×256×256` float32 3D volumes on the head node. Current workloads generate synthetic tensors on device in `prepare()`.
- **Legacy `BenchmarkTimer`:** Used `torch.cuda.synchronize()`, `time.perf_counter()`, and `max_memory_allocated()` without per-iteration events, adaptive warmup, or energy counters.
- **Legacy `gpu_scale.py --n-gpus`:** Old SLURM scripts passed `--n-gpus N`, which several per-model scripts originally rejected. Replaced by `benchmarks/sweep.py` and the `bench` runner.
