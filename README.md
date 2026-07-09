# GH200 vs A100 Bioimage Analysis Benchmark

Throughput/scaling benchmark comparing NVIDIA **GH200** (aarch64, 144 GB HBM3e) against **A100 80GB** (x86_64) on the University of Oxford **BMRC** SLURM cluster, across four common bioimage analysis (BIA) models. Built for an internal Arivis talk.

## Hardware

| Platform | GPU | VRAM | Architecture | SLURM partition |
|---|---|---|---|---|
| GH200 | NVIDIA GH200 144G HBM3e | 144 GB | aarch64 (ARM Neoverse V2) | `gpu_gh200_144gb` |
| A100 80GB | NVIDIA A100 80GB PCIe | 80 GB | x86_64 | `gpu_a100_80gb` |

Both: CUDA 12.6, PyTorch 2.6.0+cu126, submitted via SLURM/Snakemake on BMRC.

## Models benchmarked

| Model | Task | Architecture |
|---|---|---|
| Cellpose (cpsam) | Cell segmentation | ViT-H + SAM decoder |
| StarDist (PyTorch reimpl) | Nucleus detection | UNet, prob/dist dual head |
| Noise2Void | Self-supervised denoising | 2D UNet (blind-spot) |
| PlantSeg | 3D plant cell segmentation | 3D UNet (GroupNorm) |

Each model is swept over batch size (single GPU, until OOM) and GPU count (1 vs 2, via `torchrun`/DDP). See [docs/benchmark_notes.md](docs/benchmark_notes.md) for full methodology, x86→aarch64 porting notes, and result tables.

## Headline results (1 GPU)

| Model | Task | GH200 | A100 80GB | Speedup |
|---|---|---|---|---|
| Cellpose (cpsam) | Inference | ~7.0 img/s | ~4.8 img/s | **1.5×** |
| StarDist | Inference (peak) | 3062 img/s | 1366 img/s | **2.2×** |
| Noise2Void | Training | 2484 img/s | 1123 img/s | **2.2×** |
| PlantSeg 3D | Training | ~4.1 vol/s | 2.2 vol/s | **1.9×** |

GH200 scales near-linearly to 2 GPUs (1.7–2.0× over 1-GPU) across all models, and its 144 GB HBM3e removes the memory cliff that limits A100 80GB on large 3D volumes (PlantSeg at batch=8 uses 68 GB on A100).

Figures: [figures/](figures/) (batch/GPU scaling throughput, memory, efficiency). Raw data: [results/gh200/](results/gh200/) and [results/a100_80gb/](results/a100_80gb/).

## Running on BMRC

```bash
# Generate synthetic benchmark data (head node only, needs internet)
snakemake download_data -j 1

# Submit the full sweep to GH200 nodes
snakemake --profile config/profiles/slurm_gh200 --config hardware=gh200 -j 20

# Submit to A100 80GB nodes
snakemake --profile config/profiles/slurm_a100_80gb --config hardware=a100_80gb -j 20

# Dry run
snakemake -n --config hardware=gh200

# Regenerate plots from results/
snakemake plot -j 1
```

Config (models, batch sizes, GPU counts, SLURM resources) lives in [config/benchmark_config.yaml](config/benchmark_config.yaml).

## Repo layout

```
benchmarks/   per-model batch_scale.py / gpu_scale.py benchmark scripts
config/       benchmark config + SLURM/Snakemake profiles
results/      CSV outputs, one dir per hardware target
figures/      generated comparison plots
analysis/     plot_results.py — turns results/ CSVs into figures/
slurm/        SLURM submission scripts
docs/         detailed methodology and porting notes
```

See [docs/benchmark_notes.md](docs/benchmark_notes.md) for the aarch64 porting pitfalls (pixi/conda binary incompatibility, missing wheels, TensorFlow-free StarDist reimplementation, etc.) encountered while getting this running on GH200.
