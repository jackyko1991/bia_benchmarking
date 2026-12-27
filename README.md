# BIA Benchmark

Throughput, memory, energy, and multi-GPU scaling benchmarks for common bioimage-analysis (BIA) models across workstations, unified-memory desktops, and HPC GPUs (NVIDIA CUDA, AMD ROCm, and Apple MPS).

One CLI runner (`pixi run bench …`) renders the same job script for every machine. Hardware, scheduler, and environment details live in one YAML file per platform under [config/platforms/](config/platforms/). Every backend pins **PyTorch `2.14.1`** and **Cellpose `4.1.1`** so cross-platform differences reflect hardware and vendor runtime rather than framework versions.

## Contents

- [Which device should I use?](#which-device-should-i-use)
- [Results](#results)
  - [Single device](#single-device)
  - [Parallel devices](#parallel-devices)
- [Quickstart](#quickstart)
- [Models & Suites](#models--suites)
- [Supported Platforms](#supported-platforms)
- [Reports & Cost Analysis](#reports--cost-analysis)
- [Adding a Platform](#adding-a-platform)
- [Safety & Environments](#safety-guards--environments)
- [Repository Layout](#repository-layout)
- [Technical Notes](docs/benchmark_notes.md)

## Which device should I use?

**[Open the interactive device selector](https://jackyko1991.github.io/bia_benchmarking/)** to enter your dataset size, task, model type and priorities, or use the short tables below.

Open the case that matches your work. Each table lists up to five devices with their best measured speed on one GPU, and how long our own jobs waited in the queue.

<!-- selector -->
<details>
<summary><b>2D images, inference, transformer models</b>: start with MI355X 288 GB</summary>

| Device | Cellpose (images/s) | μSAM2 (images/s) | Typical queue |
| --- | --- | --- | --- |
| MI355X 288 GB | 12.7 | 191 | under 1 min |
| GH200 144 GB | 6.98 | 86.8 | 11 min |
| GH200 96 GB | 6.83 | 81.6 | 1 min |
| A100 80 GB | 4.8 | 42.5 | 84 min |
| A100 40 GB | 4.26 | 39.4 | 39 min |

</details>

<details>
<summary><b>2D images, inference, convolutional models</b>: start with MI355X 288 GB</summary>

| Device | InstanSeg (images/s) | StarDist (images/s) | Noise2Void (images/s) | Typical queue |
| --- | --- | --- | --- | --- |
| MI355X 288 GB | 52.1 | 3,086 | 41,820 | under 1 min |
| GH200 144 GB | 36.9 | 3,129 | 49,380 | 11 min |
| GH200 96 GB | 38.3 | 2,721 | 44,550 | 1 min |
| A100 80 GB | 30.6 | 1,378 | 22,720 | 84 min |
| A100 40 GB | 29.5 | 1,214 | 20,100 | 39 min |

</details>

<details>
<summary><b>3D volumes, inference</b>: start with GH200 144 GB</summary>

| Device | PlantSeg (3D) (volumes/s) | μSAM2 (3D) (volumes/s) | Typical queue |
| --- | --- | --- | --- |
| GH200 144 GB | 44.4 | 0.237 | 11 min |
| GH200 96 GB | 38.4 | 0.234 | 1 min |
| A100 80 GB | 18.2 | 0.137 | 84 min |
| A100 40 GB | 15.3 | 0.125 | 39 min |
| MI355X 288 GB | 36.7 | 0.018 | under 1 min |

</details>

<details>
<summary><b>2D images, training</b>: start with MI355X 288 GB</summary>

| Device | Noise2Void (images/s) | Typical queue |
| --- | --- | --- |
| MI355X 288 GB | 4,439 | under 1 min |
| GH200 96 GB | 3,795 | 1 min |
| GH200 144 GB | 3,698 | 11 min |
| A100 80 GB | 2,987 | 84 min |
| A100 40 GB | 2,625 | 39 min |

</details>

<details>
<summary><b>3D volumes, training</b>: start with GH200 144 GB</summary>

| Device | PlantSeg (3D) (volumes/s) | Typical queue |
| --- | --- | --- |
| GH200 144 GB | 11.3 | 11 min |
| GH200 96 GB | 10.7 | 1 min |
| MI355X 288 GB | 7.02 | under 1 min |
| A100 80 GB | 5.66 | 84 min |
| A100 40 GB | 4.81 | 39 min |

</details>
<!-- /selector -->

These tables put devices that ran every model first, then rank them by speed over all the models. Also consider:

- **Dataset size:** for small jobs a workstation without a queue often finishes first; for large ones the faster cluster GPU makes up for the wait.
- **Model type:** in 2D, transformer models gain most from the MI355X; for convolutional ones the MI355X and GH200 are close, and the better one depends on the model. In 3D the GH200 leads for both.
- **Memory:** large 3D volumes and training need more GPU memory, see the [largest batches](#single-device).
- **Energy, access and cost:** the fastest device is not always the most efficient, and you need an account on each cluster.

---

## Results

Images and volumes are synthetic and already in memory, so these numbers show the hardware and its software, not disk or network speed. Speeds exclude model loading and warm-up unless stated.

### Single device

One GPU, with the batch size that gave the best speed on that device.

- **2D transformer models run fastest on the MI355X:** about 1.8× the best GH200 for Cellpose and 2.2× for μSAM2. For the small convolutional networks StarDist and Noise2Void, inference on the MI355X is equal or slower (0.99× and 0.85×). The transformers ran in 16-bit and these two in 32-bit, so number format may explain part of the difference.
- **3D models run fastest on the GH200.** For 3D μSAM2, AMD's library falls back to slow routines and the MI355X is about 13× slower.
- **The TPU v5e is fastest for the small 2D networks:** about 1.5× the best GPU for Noise2Void inference and 14% ahead for StarDist. It cannot run Cellpose or InstanSeg, is very slow for μSAM2 (about 40 s per image), and has little room for 3D volumes.
- **Larger batches help some models much more than others.** On the large GPUs Cellpose gains about 10%; PlantSeg, StarDist and Noise2Void gain several times over.
- **The fastest device is not always the most efficient.** The A100s use the least energy per Cellpose image.

![Best speed of each model on each device](docs/img/single_device/peak_speed.png)

![Speed at different batch sizes](docs/img/single_device/batch_size.png)

![Energy per image or volume](docs/img/single_device/energy.png)

Energy is what each GPU's own counter reports. It leaves out the rest of the computer, and vendors may not count exactly the same parts.

<details>
<summary><b>Largest batch that ran on each device</b> (table)</summary>

<!-- batch-table -->
| Device | Cellpose | μSAM2 | InstanSeg | StarDist | Noise2Void | PlantSeg (3D) | μSAM2 (3D) | Noise2Void training | PlantSeg (3D) training |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| MI355X 288 GB | 128 | 64 | 256 | 512 | 8,192 | 64 | 1 | 128 | 8 |
| GH200 144 GB | 64 | 32 | 512 | 2,048 | 32,768 | 32 | 4 | 8,192 | 16 |
| GH200 96 GB | 64 | 32 | 512 | 1,024 | 16,384 | 32 | 2 | 4,096 | 8 |
| A100 80 GB | 32 | 32 | 256 | 1,024 | 16,384 | 16 | 2 | 4,096 | 8 |
| A100 40 GB | 16 | 32 | 128 | 512 | 8,192 | 8 | 1 | 2,048 | 4 |
| RTX A4500 20 GB | 8 | 16 | 64 | 256 | 4,096 | 4 | out of memory | 1,024 | 2 |
| Quadro RTX 4000 8 GB | 4 | 8 | 32 | 128 | 1,024 | 2 | out of memory | 512 | out of memory |
| T4 16 GB (Colab) | 8 | 16 | 64 | 128 | 2,048 | 4 | out of memory | 1,024 | 1 |
| TPU v5e (Colab) | unsupported | 2 | unsupported | 512 | 16,384 | 2 | out of memory | 512 | 1 |
<!-- /batch-table -->

Batch sizes were doubled until memory ran out, a run failed, or the time limit was reached, so some devices could go higher.

</details>

### Parallel devices

One dataset of 20,000 images (Cellpose) or 20,000 volumes (PlantSeg) is split over several GPUs. Each GPU works through its own share without communicating with the others, as when segmenting a large screen.

**On one cluster**

- **Speed scales almost perfectly:** 92–96% of perfect scaling, up to 16 MI355X GPUs on two nodes and 4 GH200 GPUs on two nodes.
- **More GPUs do not always finish sooner.** On Zenith, 8 and 16 GPUs both took about 10 minutes in total, because every GPU first spends minutes loading and warming up. On BMRC, asking for more GPUs meant a longer wait in the queue.

![Speed and efficiency on 1 to 16 GPUs](docs/img/parallel_devices/scaling.png)

![Total time from submission to last result](docs/img/parallel_devices/total_time.png)

**Over four systems at once** (two clusters and two workstations, 15 GPUs)

- **Split the work by measured speed, not equally.** With equal shares everyone waits for the slowest GPU; splitting by speed was 21× faster for Cellpose and 17× for PlantSeg.
- **Compared with the 8 MI355X GPUs alone,** all 15 GPUs were 1.2× as fast for Cellpose and 1.7× for PlantSeg.
- **Queues can cancel the gain.** Including the wait for one cluster, the last result came almost 4 hours after submission, so this pays off for large datasets or short queues.

![One dataset over four systems](docs/img/parallel_devices/combined.png)

All figures are also available as SVG in [docs/img/](docs/img/). Redraw them with `python -m analysis.readme_figures`.

---

## Quickstart

**Prerequisites:** [pixi](https://pixi.sh) installed locally. Remote SSH and SLURM targets are reached through their `hpcx` profile (`bmrc`, `isambard-ai`, `zenith`, `kirpc602`, …), reusing an active login session you started yourself — `bench` never prompts for credentials.

| Command | Purpose |
|---|---|
| `pixi run bench list` | Show all platforms, tiers, transports, and readiness checks |
| `pixi run bench probe <platform>` | Read-only check of target arch, GPUs, quotas, and paths |
| `pixi run bench setup <platform>` | Push code, install the environment, and prefetch Cellpose weights |
| `pixi run bench cost <platform> --suite <suite>` | Print upper-bound GPU-hours before submitting |
| `pixi run bench render <platform> --suite <suite> -v` | Write rendered job scripts to `runs/` and print them |
| `pixi run bench run <platform> --suite <suite> [--yes]` | Push and run locally/via SSH, or submit via `sbatch` (SLURM requires `--yes`) |
| `pixi run bench status <platform>` | Check `squeue` for this platform's jobs (SLURM only) |
| `pixi run bench combined --use <platform>:<gpus>,… [--yes]` | Split one dataset over several platforms; without `--yes` it only shows the plan and cost |
| `pixi run bench fetch <platform>` | `rsync` `results/<platform>/` back and redact serials/UUIDs |
| `pixi run plot` | Generate `figures/` and `figures/tables/` from `results/` |

<details>
<summary>Useful flags</summary>

**Useful flags** (for `render`, `cost`, and `run`):
- `--models a,b` — restrict the run to a comma-separated subset of models.
- `--one-job` — combine the `single` suite into one job instead of one job per model.
- `--dry-run` — (`run` only) render scripts and print cost without pushing or submitting.

</details>

### Onboarding a new platform

<details>
<summary>Steps</summary>

1. Run `bench probe <platform>` and fill in `remote_root`, `cache_root`, and `slurm.account` (if applicable) in its YAML until `bench list` reports `ok`.
2. Run `bench setup <platform>`, then `bench run <platform> --suite preflight`.
3. Run `--suite smoke` and verify `steps.tsv` and the CSVs (every row `ok`, sensible timings).
4. Run `--suite single`, then `--suite scale` last (highest GPU-hour cost).

> Validate changes on a known baseline (`kirpc541_rtx4000` and `bmrc_gh200`) before spending allocation on a new platform.

</details>

---

## Models & Suites

### Models

Workloads are defined in [benchmarks/workloads.py](benchmarks/workloads.py); batch sizes, iteration counts, and time budgets live in [config/benchmark_config.yaml](config/benchmark_config.yaml).

| Model | Task | Architecture | Input | Default modes |
|---|---|---|---|---|
| Cellpose 4.1.1 (`cpsam`) | Cell segmentation | Transformer (ViT-L) | `512×512` RGB | `infer` |
| StarDist (PyTorch reimpl.) | Nucleus detection | UNet, prob/dist dual head (32 rays) | `256×256` | `infer` |
| Noise2Void | Self-supervised denoising | 2D UNet (blind-spot) | `64×64` patches | `train`, `infer` |
| PlantSeg | 3D cell segmentation | 3D UNet (GroupNorm) | `64×256×256` | `train`, `infer` |
| μSAM2 (`hvit_t_cells`) | Cell segmentation, 2D and 3D | Transformer encoder (SAM2 Hiera) + 3D-convolution decoder (UniSAM2) | `512×512`, `32×512×512` | `infer` |
| InstanSeg | Nucleus and cell segmentation | Convolutional U-Net (`fluorescence_nuclei_and_cells`), post-processing included | `512×512`, 2 channels | `infer` |

### Suites

Every job runs `preflight` first and aborts immediately if it fails.

| Suite | What it runs | When to use |
|---|---|---|
| `preflight` | Backend check, `conv2d`/`conv3d`/`matmul`/`fp16` on device vs CPU (catches silent CPU fallback), and one forward pass per model (`--dist` adds an NCCL/RCCL `all_reduce`) | First contact with a new platform (~1–5 min runtime; 10 min timeout) |
| `smoke` | Every model/mode at batch sizes `1, 2` with `2` iterations | After `setup`, before any full sweep |
| `single` | Full single-GPU batch-size sweep, stopping at the first non-`ok` point (OOM, timeout, etc.) | Main throughput & memory result |
| `scale` | Fixed global batch across `1/2/4/8` GPUs (clipped to `gpus_per_node`) via `torch.distributed.run --standalone` | Multi-GPU DDP scaling |
| `ep_smoke`, `ep` | One dataset split over independent single-GPU workers, on one or more nodes | Parallel throughput without communication between GPUs |

### Outputs

<details>
<summary>Files of a run</summary>

Each run writes to `results/<platform>/<run_id>/`:
- `<model>/batch_scale_<mode>.csv` and `<model>/gpu_scale_<mode>.csv` — per-point throughput, memory, timing variance, energy (`batch` only), and status.
- `sysinfo.json` — GPU memory size/type, power limit, clocks, host memory, and CPU info.
- `env.json` — exact package versions and relevant environment variables.
- `steps.tsv` — exit code and duration for every step.
- `queue.tsv` — submit/start timestamps and node info (SLURM jobs only), used for queue-wait planning.

`bench fetch` automatically redacts device serial numbers and UUIDs from `sysinfo.json` and `env.json` so results are safe to commit.

</details>

---

## Supported Platforms

`pixi run bench list` prints the live registry directly from [config/platforms/](config/platforms/), including readiness checks.

### Active platforms

| Platform | Hardware | Tier / Memory | Backend (Arch) | Transport (GPUs) | Notes |
|---|---|---|---|---|---|
| `kirpc541_rtx4000` | Quadro RTX 4000 8 GB | workstation / discrete | cuda (`x86_64`) | local (1) | Expect early OOM on Cellpose / PlantSeg |
| `kirpc602` | 2× RTX A4500 20 GB | workstation / discrete | cuda (`x86_64`) | ssh (2) | |
| `bmrc_a100_40gb` | A100 40 GB (BMRC) | datacenter / discrete | cuda (`x86_64`) | slurm (4) | `gpu_a100_40gb` |
| `bmrc_a100_80gb` | A100 80 GB PCIe (BMRC) | datacenter / discrete | cuda (`x86_64`) | slurm (4) | `gpu_a100_80gb` |
| `bmrc_gh200` | GH200 144 GB HBM3e (BMRC) | datacenter / coherent | cuda (`aarch64`) | slurm (2) | Uses `pixi-pack` (`install: pack`) |
| `isambard_gh200` | GH200 (Isambard-AI) | datacenter / coherent | cuda (`aarch64`) | slurm (4) | `workq`; caches in `$SCRATCHDIR` |
| `zenith_mi355x` | AMD MI355X 288 GB (Zenith, CSD3) | datacenter / discrete | rocm (`x86_64`) | slurm (8) | Multi-node jobs take whole nodes |
| `colab_t4` | T4 16 GB (Google Colab) | cloud / discrete | cuda (`x86_64`) | colab (1) | Billed in compute units |
| `colab_tpu_v5e` | TPU v5e (Google Colab) | cloud | xla (`x86_64`) | colab (1) | `tpu` env; often no machine available |

### Reserved platforms

<details>
<summary>Platforms prepared but not in use yet</summary>

Defined with `enabled: false` (marked `-` in `bench list`):

| Platform | Hardware | Tier / Memory | Backend (Arch) | Transport (GPUs) | Notes |
|---|---|---|---|---|---|
| `dgx_spark` | DGX Spark (GB10) | desktop_unified / unified | cuda (`aarch64`) | ssh (1) | Uses `cuda13` env (`sm_121`) |
| `amd_halo` | AMD Strix Halo (`gfx1151`) | desktop_unified / unified | rocm (`x86_64`) | ssh (1) | Verify `gfx1151` arch support |
| `mac_studio` | Mac Studio (Apple Silicon) | desktop_unified / unified | mps (`arm64`) | ssh (1) | Energy not measured (`none`) |
| `macbook_pro` | MacBook Pro (Apple Silicon) | desktop_unified / unified | mps (`arm64`) | ssh (1) | Energy not measured (`none`) |

</details>

<details>
<summary>What tier and memory model mean</summary>

- **Tiers:** `workstation` (discrete desktop GPU), `desktop_unified` (shared CPU/GPU SoC memory), `datacenter` (HPC nodes under SLURM).
- **Memory models:** `discrete` (separate VRAM), `coherent` (GH200 HBM + LPDDR5X over NVLink-C2C), `unified` (single CPU/GPU memory pool).

</details>

Results are always tagged with `platform`, `tier`, `vendor`, `backend`, `arch`, and `memory_model` so reports can group by any dimension.

---

## Reports & Cost Analysis

```bash
pixi run plot
# or with options:
python analysis/plot_results.py --results-dir results --figures-dir figures \
    --all-runs --include-legacy --costs config/costs.yaml
```

<details>
<summary>What is generated, cost model and flags</summary>

[analysis/plot_results.py](analysis/plot_results.py) generates:
- **Figures (`figures/`):** per-platform batch scaling, peak throughput by tier and architecture class, throughput per GB (split by `mem_metric`), energy efficiency, status heatmap, multi-GPU scaling, and placement scatter (time-to-solution vs £/image).
- **Tables (`figures/tables/`):** CSV and Markdown summaries for `peak_throughput`, `gpu_variants`, `planning`, `memory_frontier` (+ `memory_frontier_matrix`), and `placement` (`placement.md`).

[config/costs.yaml](config/costs.yaml) models owned TCO (amortised capex/opex + measured electricity) vs allocated HPC GPU-hour rates, combined with measured wait times from `results/*/queue.tsv` (falling back to configured defaults). Fill in the `TODO` monetary values before quoting cost figures.

Key CLI flags:
- `--all-runs` — plot every `run_id` instead of only the latest per platform/model/mode.
- `--include-legacy` — include pre-platform legacy BMRC runs alongside newer runs.
- `--costs <path>` — override the cost model YAML.

</details>

---

## Adding a Platform

<details>
<summary>Steps</summary>

1. Copy the closest file in [config/platforms/](config/platforms/) to `<name>.yaml`. Field descriptions are in [config/platforms/_schema.md](config/platforms/_schema.md).
2. Set `remote_root` and `cache_root` (shell variables are expanded on the target). Always place `cache_root` on project or scratch space, never a small `$HOME` quota.
3. For SLURM clusters, set `slurm.gpu_flag` (e.g. `--gres=gpu:{n}` or `--gpus={n}`), `partition`, and `account`.
4. Confirm `pixi run bench list` reports `ok` (any `TBD` placeholders are flagged), then run `pixi run -e cuda test` to verify every platform renders valid job scripts.

</details>

---

## Safety Guards & Environments

<details>
<summary>Cost safety and environments</summary>

**Cost safety** (GPU time is billed even when idle):
- `bench run` refuses to submit SLURM jobs without `--yes`; run `bench cost` first to inspect the upper bound.
- Generated scripts use `set -euo pipefail` with an `ERR` trap and run `preflight` first under a timeout — any failure terminates the job immediately.
- Every model/mode step runs under `timeout` (`model_budget_s`, smoke 240 s, scale 900 s) with a per-point watchdog (`point_timeout_s`). Failed steps are logged in `steps.tsv` and skipped so remaining models still run.
- `#SBATCH --time` equals the sum of step budgets plus preflight and a fixed setup margin.
- `bench setup` and `bench run` refuse platforms that still have `TBD` placeholders.

**Environments:**
- [envs/pixi.sh](envs/pixi.sh) wraps `pixi` on every target. It stores one binary per OS/arch in `~/.pixi/bin-<os>-<arch>/` (avoiding `Exec format error` on shared `$HOME` filesystems), strips conda from `PATH`, and redirects caches and `TMPDIR` under `BENCH_CACHE_ROOT`.
- `env.install: pixi` installs directly on the login node with `pixi install --frozen -e <env>`.
- `env.install: pack` builds a self-extracting [pixi-pack](https://github.com/Quantco/pixi-pack) archive for the target arch (used for BMRC GH200, where login nodes are x86 and compute nodes are offline); jobs unpack it once under `flock` into `$BENCH_CACHE_ROOT/envs/`.

</details>

For full measurement methodology (adaptive warmup, memory metrics, energy loop, failure statuses), ROCm/MPS/unified-memory caveats, porting pitfalls, and legacy PyTorch 2.6 BMRC results, see [docs/benchmark_notes.md](docs/benchmark_notes.md).

---

## Repository Layout

<details>
<summary>Folders and files</summary>

```text
bench/                   CLI runner, platform registry, job rendering, transport (local / ssh / sbatch)
benchmarks/sweep.py      Single entry point: batch sweep (1 device) and GPU scaling (torchrun)
benchmarks/workloads.py  Model workloads (setup / prepare / step)
benchmarks/preflight.py  Fail-fast device, op, model, and distributed checks
benchmarks/common/       Device abstraction (cuda/rocm/mps/cpu), CSV schema, energy, sysinfo
benchmarks/<model>/      Model definitions (StarDist, Noise2Void, PlantSeg UNets)
config/                  benchmark_config.yaml, costs.yaml, and platforms/*.yaml
envs/pixi.sh             Arch-aware pixi wrapper and cache redirection
analysis/                plot_results.py, cost/table helpers, styling (results/ → figures/)
results/  figures/       Raw CSV/JSON/TSV outputs per platform/run; generated PNGs and tables
runs/                    Rendered job scripts (git-ignored)
tests/                   Unit tests (pixi run -e cuda test)
docs/                    Technical notes, backend caveats, and legacy BMRC baseline
```

</details>
