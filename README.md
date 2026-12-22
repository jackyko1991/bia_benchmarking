# BIA Benchmark — multi-platform GPU benchmark for bioimage analysis

Throughput, memory, energy and multi-GPU scaling of four common bioimage-analysis (BIA) models
on workstations, unified-memory desktops and HPC GPUs: NVIDIA (CUDA), AMD (ROCm) and Apple (MPS).
One runner (`pixi run bench …`) renders the same job script for every machine; hardware,
scheduler and environment live in one YAML per platform under [config/platforms/](config/platforms/).

## Models

| Model | Task | Architecture | Input | Modes |
|---|---|---|---|---|
| Cellpose 4.1.1 (cpsam) | Cell segmentation | ViT-H + SAM decoder | 512×512 RGB | infer |
| StarDist (PyTorch reimpl.) | Nucleus detection | UNet, prob/dist dual head (32 rays) | 256×256 | infer |
| Noise2Void | Self-supervised denoising | 2D UNet (blind-spot) | 64×64 patches | train, infer |
| PlantSeg | 3D cell segmentation | 3D UNet (GroupNorm) | 64×256×256 | train, infer |

Workloads are defined once in [benchmarks/workloads.py](benchmarks/workloads.py); sizes, iteration
counts and budgets in [config/benchmark_config.yaml](config/benchmark_config.yaml).

## Platforms

| Platform | Hardware | Tier | Arch | Backend | Memory | Transport | GPUs/node | Status |
|---|---|---|---|---|---|---|---|---|
| `kirpc541_rtx4000` | Quadro RTX 4000 8 GB | workstation | x86_64 | cuda | discrete | local | 1 | enabled |
| `kirpc602` | workstation GPU (filled from `bench probe`) | workstation | x86_64 | cuda | discrete | ssh | 1 | enabled |
| `bmrc_a100_40gb` | A100 40 GB (BMRC) | datacenter | x86_64 | cuda | discrete | slurm | 4 | enabled |
| `bmrc_a100_80gb` | A100 80 GB PCIe (BMRC) | datacenter | x86_64 | cuda | discrete | slurm | 4 | enabled |
| `bmrc_gh200` | GH200 144 GB HBM3e (BMRC) | datacenter | aarch64 | cuda | coherent | slurm | 2 | enabled |
| `isambard_gh200` | GH200 (Isambard-AI) | datacenter | aarch64 | cuda | coherent | slurm | 4 | enabled |
| `zenith_mi355x` | AMD MI355X 288 GB (Zenith, CSD3) | datacenter | x86_64 | rocm | discrete | slurm | 8 | enabled; account/RDS path still `TBD` |
| `dgx_spark` | DGX Spark (GB10) | desktop_unified | aarch64 | cuda (CUDA 13) | unified | ssh | 1 | reserved |
| `amd_halo` | AMD Strix Halo (gfx1151) | desktop_unified | x86_64 | rocm | unified | ssh | 1 | reserved |
| `mac_studio` | Mac Studio (Apple Silicon) | desktop_unified | arm64 | mps | unified | ssh | 1 | reserved |
| `macbook_pro` | MacBook Pro (Apple Silicon) | desktop_unified | arm64 | mps | unified | ssh | 1 | reserved |

`pixi run bench list` prints this table from the YAML files, with a readiness check per platform.

**Tiers** — `workstation` (discrete desktop GPU), `desktop_unified` (one SoC with CPU and GPU sharing
memory: Mac, DGX Spark, Strix Halo), `datacenter` (HPC nodes under SLURM).
**Memory models** — `discrete` (separate VRAM), `coherent` (GH200: HBM + LPDDR5X over NVLink-C2C,
GPU-visible host memory), `unified` (single memory pool). Results are always tagged with platform,
tier, vendor, backend, arch and memory model so plots can group by any of them.

## Quickstart

```bash
pixi run bench list                                   # platforms, tiers, transports, readiness
pixi run bench probe   <platform>                     # arch, GPUs, quota, paths on the target (read-only)
pixi run bench setup   <platform>                     # push code, install env, prefetch Cellpose weights
pixi run bench cost    <platform> --suite single      # upper-bound GPU-hours before you submit
pixi run bench render  <platform> --suite smoke -v    # write job scripts to runs/ and print them
pixi run bench run     <platform> --suite smoke --yes # run locally / over ssh, or sbatch (slurm needs --yes)
pixi run bench status  <platform>                     # squeue for this platform's jobs
pixi run bench fetch   <platform>                     # rsync results/<platform>/ back
pixi run plot                                         # figures/ from everything in results/
```

`--models a,b` limits the models; `--one-job` puts the whole `single` suite in one job instead of
one job per model; `bench run --dry-run` renders and prints the cost without submitting.
Remote platforms are reached through their hpcx profile (`bmrc`, `isambard-ai`, `zenith`, …),
which reuses a login you started yourself; `bench` never prompts for credentials.

### Suites

| Suite | What | When |
|---|---|---|
| `preflight` | backend check, conv2d/conv3d/matmul/fp16 on device vs CPU (catches silent CPU fallback), one forward pass per model; `--dist` adds an NCCL/RCCL all_reduce | first contact with a new platform (≈5 min job) |
| `smoke` | every model/mode at batch 1, 2 with 2 iterations | after setup, before any full run |
| `single` | full batch-size sweep on 1 GPU until the first non-ok point | main result |
| `scale` | fixed global batch over 1/2/4/8 GPUs (DDP via `torch.distributed.run`), clipped to `gpus_per_node` | multi-GPU scaling |

Every job runs preflight first. Results go to `results/<platform>/<run_id>/<model>/{batch,gpu}_scale_<mode>.csv`
plus `sysinfo.json` (GPU memory size/type, power limit, clocks, host memory, CPU), `env.json`
(package versions, relevant env vars) and `steps.tsv` (exit code and duration of every step).

### Recommended order on a new platform

1. `bench probe` → fill `remote_root`, `cache_root`, `slurm.account` in the YAML until `bench list` says `ok`.
2. `bench setup`, then `bench run --suite preflight`, then `--suite smoke`.
3. Check `steps.tsv` and the smoke CSVs (every row `ok`, sensible timings), then `--suite single`.
4. `--suite scale` last (most GPU-hours).

On the workstation and on BMRC GH200 (known baseline) run the new runner end-to-end first and
compare with the legacy numbers before spending allocation on platforms not yet validated (Zenith).

## Adding a platform

1. Copy the closest file in `config/platforms/` to `<name>.yaml`; keys are documented in
   [config/platforms/_schema.md](config/platforms/_schema.md) (tier, arch, vendor, backend,
   memory_model, transport, hpcx_profile, gpus_per_node, remote_root, cache_root, env, slurm, warmup, energy).
2. `remote_root` / `cache_root` may use shell variables; they are expanded on the target.
   Put `cache_root` on project/scratch space, never the small `$HOME` quota.
3. For SLURM set `slurm.gpu_flag` (e.g. `--gres=gpu:{n}` or `--gpus={n}`), `partition`, `account`.
4. `pixi run bench list` must show `ok` (placeholders containing `TBD` are reported); then follow
   the recommended order above. `pixi run -e cuda test` checks that every platform renders valid job scripts.

## Measurement methodology

- **Same work everywhere.** Each workload builds inputs and targets on the device in `prepare()`
  (not timed); `step()` is one timed iteration. Cellpose is the exception by design: its host
  pre/post-processing is part of a real `model.eval` call and is timed.
- **Adaptive warmup.** At least `warmup.min` iterations, then until two consecutive iterations agree
  within 5 %, at most `warmup.max` (default 3/20; Zenith 5/30 for MIOpen kernel search). The number
  used is recorded in `warmup_iters_used`. The scale suite uses a fixed count so all ranks stay in step.
- **Timing.** Throughput = `batch × n_iters / total_s`, where `total_s` is wall time between a
  device sync before and after the loop. Per-iteration times come from CUDA/HIP (and MPS where available)
  events recorded without extra host syncs; they give `iter_time_mean_s`, `iter_time_std_s` and the CV.
  `cudnn.benchmark` (MIOpen autotuning on ROCm) is on everywhere.
- **Memory** (`mem_metric` column):
  - `allocator_peak` — `torch.cuda.max_memory_allocated` (CUDA and ROCm): tensors only, excludes
    the caching-allocator reserve and the CUDA/HIP context.
  - `driver_alloc` — peak of `torch.mps.driver_allocated_memory` polled every 20 ms (MPS): everything
    the Metal driver allocated for the process, so it is larger than an allocator peak.
  - `none` — CPU runs.
  Do not compare memory or throughput-per-GB across different `mem_metric` values without saying so.
- **Energy** (`--energy`, per-platform `energy: true`; `energy_method` column):
  - `energy_counter` — hardware energy counter read before/after the timed loop
    (NVML `nvmlDeviceGetTotalEnergyConsumption`, amdsmi `amdsmi_get_energy_count`), in-process, no subprocess.
  - `avg_power_smoothed` — fallback: driver average power polled every 100 ms × duration. Smoothed;
    misses short peaks, so it is reported separately.
  - `none` — not measured (Apple, CPU, or no reader). Multi-GPU energy is the sum over ranks.
- **Status** column: `ok`, `oom`, `unsupported_op` (operator/dtype not implemented on this backend,
  no kernel image for this GPU), `timeout` (per-point watchdog), `error` (anything else). OOM is
  detected from `torch.OutOfMemoryError` first, then from the CUDA/HIP/MPS error text. A non-ok
  point is written to the CSV with `error_msg` and ends that model's batch sweep; the job moves on to the next model.
- **Pinned software.** torch **2.14.1** and cellpose **4.1.1** in every bench environment:
  `cuda` (CUDA 12.6 wheels; x86_64 + aarch64), `cuda13` (CUDA 13 wheels; DGX Spark sm_121),
  `rocm` (ROCm 7.2 wheels; MI355X gfx950, later Strix Halo), `mps` (macOS arm64). Cross-platform
  differences are therefore hardware and vendor runtime, not framework version. `env.json` records
  the exact versions of each run.

### Methodology change vs the legacy BMRC results

The old per-model `gpu_scale.py` scripts generated each batch with NumPy on the host *inside* the
timed loop, so their numbers were host-bound: StarDist 1-GPU `gpu_scale` reached 307 img/s on GH200
while `batch_scale` on the same GPU measured ~3000 img/s. Legacy GPU-scaling numbers are therefore not
comparable with anything new, and the `scale` suite is re-run on every platform (including BMRC).
The new `benchmarks/sweep.py` keeps the legacy `batch_scale` step semantics, so single-GPU sweeps
remain comparable apart from the framework upgrade.

## Environments

- [`envs/pixi.sh`](envs/pixi.sh) wraps pixi on every target. It keeps one pixi binary per OS/arch
  in `~/.pixi/bin-<os>-<arch>/` (BMRC shares `$HOME` between x86 login nodes and aarch64 GH200 nodes,
  so a single `~/.pixi/bin/pixi` gave `Exec format error`), strips conda from `PATH`, and when
  `BENCH_CACHE_ROOT` is set sends every cache and `TMPDIR` (pixi, uv, HF, torch, Cellpose weights,
  MIOpen db) under it.
- `env.install: pixi` — `pixi install --frozen -e <env>` on the login node (same arch as the compute nodes).
- `env.install: pack` — BMRC GH200: no aarch64 login node and offline compute nodes. `bench setup`
  builds a self-extracting [pixi-pack](https://github.com/Quantco/pixi-pack) for `linux-aarch64`
  on the x86 login node; the job unpacks it once into `$BENCH_CACHE_ROOT/envs/` and sources `activate.sh`.

## Cost safety

GPU time is billed even when idle (Zenith charges per allocated GPU-hour).

- `bench run` on a SLURM platform refuses to submit without `--yes`; `bench cost` shows the upper bound first.
- Job scripts use `set -euo pipefail` and an ERR trap; preflight runs first under `timeout` and a
  failure ends the job immediately.
- Every model/mode step runs under `timeout` (`model_budget_s`, smoke 240 s, scale 900 s); each
  batch-size point has a watchdog (`point_timeout_s`). A failed step is logged in `steps.tsv` and the
  job continues with the next one.
- `#SBATCH --time` is the sum of step budgets + preflight + a fixed margin, never more.
- `bench setup` and `bench run` refuse platforms with placeholder (`TBD`) accounts or paths.

## Legacy results (torch 2.6, BMRC)

GH200 vs A100 80 GB, 1 GPU, from the original BMRC Snakemake runs (CUDA 12.6, PyTorch 2.6.0+cu126).
Single-GPU batch-sweep numbers; see the methodology note above for why legacy GPU-scaling numbers are not reused.

| Model | Task | GH200 | A100 80GB | Speedup |
|---|---|---|---|---|
| Cellpose (cpsam) | Inference | ~7.0 img/s | ~4.8 img/s | **1.5×** |
| StarDist | Inference (peak) | 3062 img/s | 1366 img/s | **2.2×** |
| Noise2Void | Training | 2484 img/s | 1123 img/s | **2.2×** |
| PlantSeg 3D | Training | ~4.1 vol/s | 2.2 vol/s | **1.9×** |

The GH200's 144 GB HBM3e removes the memory cliff that limits A100 80 GB on large 3D volumes
(PlantSeg at batch 8 uses 68 GB on A100). Raw data: [results/gh200/](results/gh200/),
[results/a100_80gb/](results/a100_80gb/).

## Repo layout

```
bench/                 runner: platform registry, job rendering, transport (local / hpcx ssh / sbatch)
benchmarks/sweep.py    single entry point: batch sweep (1 device) and GPU-count scaling (torchrun)
benchmarks/workloads.py  the four workloads (setup / prepare / step)
benchmarks/preflight.py  fail-fast device and model checks
benchmarks/common/     device layer (cuda/rocm/mps/cpu), CSV schema, energy, sysinfo
benchmarks/<model>/    model definitions (StarDist, N2V, PlantSeg UNets)
config/                benchmark_config.yaml (workload) + platforms/*.yaml (hardware)
envs/pixi.sh           arch-aware pixi wrapper
analysis/              plot_results.py — results/ CSVs → figures/
results/  figures/     CSV outputs per platform/run, generated plots
runs/                  rendered job scripts (git-ignored)
tests/                 unit tests (pixi run -e cuda test)
docs/                  methodology and porting notes
```

See [docs/benchmark_notes.md](docs/benchmark_notes.md) for porting pitfalls (aarch64 wheels,
TensorFlow-free StarDist, Cellpose v4 API) and multi-platform notes (ROCm, MPS, unified memory).
