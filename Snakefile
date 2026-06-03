"""
BIA Benchmark Snakemake workflow.

Usage (submit to GH200 cluster):
    snakemake --profile config/profiles/slurm_gh200 \
              --config hardware=gh200 -j 20

Usage (submit to A100 40 GB):
    snakemake --profile config/profiles/slurm_a100_40gb \
              --config hardware=a100_40gb -j 20

Usage (dry-run, local):
    snakemake -n --config hardware=gh200

Download data (head node, no cluster):
    snakemake download_data -j 1

Plot results (head node):
    snakemake plot -j 1
"""

import os
from pathlib import Path

configfile: "config/benchmark_config.yaml"

# Resolved at runtime via --config hardware=gh200
HARDWARE = config.get("hardware", "gh200")

DATA_DIR   = config["data_dir"]
RESULTS    = config["results_dir"]
FIGURES    = config["figures_dir"]

MODELS     = config["models"]
BATCH_SIZES = config["batch_sizes"]
GPU_COUNTS  = config["gpu_counts"]

PIXI = "pixi run --frozen python"


# ─────────────────────────────────────────────────────────────────────────────
# Helper
# ─────────────────────────────────────────────────────────────────────────────

def batch_size_str(model):
    bs = BATCH_SIZES.get(model, BATCH_SIZES["default"])
    return ",".join(str(b) for b in bs)


def modes_for(model):
    return config["modes"].get(model, ["infer"])


def slurm_res(key):
    return config["slurm"][HARDWARE][key]


# ─────────────────────────────────────────────────────────────────────────────
# Target rules
# ─────────────────────────────────────────────────────────────────────────────

rule all:
    input:
        expand(
            f"{RESULTS}/{HARDWARE}/{{model}}/batch_scale_{{mode}}.csv",
            model=MODELS,
            mode=["infer"],
        ),
        expand(
            f"{RESULTS}/{HARDWARE}/{{model}}/batch_scale_train.csv",
            model=[m for m in MODELS if "train" in modes_for(m)],
        ),
        expand(
            f"{RESULTS}/{HARDWARE}/{{model}}/gpu_scale_{{mode}}.csv",
            model=MODELS,
            mode=["infer"],
        ),
        expand(
            f"{FIGURES}/batch_scaling_{HARDWARE}.png",
            hardware=[HARDWARE],
        ),
        expand(
            f"{FIGURES}/gpu_scaling_{HARDWARE}.png",
            hardware=[HARDWARE],
        ),


rule plot:
    input:
        expand(
            f"{RESULTS}/{{hardware}}/{{model}}/batch_scale_{{mode}}.csv",
            hardware=config["hardware"],
            model=MODELS,
            mode=["infer"],
        ),
    output:
        expand(f"{FIGURES}/batch_scaling_{{hardware}}.png", hardware=config["hardware"]),
        expand(f"{FIGURES}/gpu_scaling_{{hardware}}.png",   hardware=config["hardware"]),
        f"{FIGURES}/comparison_all.png",
    localrule: True
    shell:
        f"{PIXI} analysis/plot_results.py"


# ─────────────────────────────────────────────────────────────────────────────
# Data download  (localrule = runs on head node, no SLURM)
# ─────────────────────────────────────────────────────────────────────────────

rule download_data:
    output:
        touch(f"{DATA_DIR}/.downloaded"),
    localrule: True
    shell:
        f"{PIXI} data/download_datasets.py --data-dir {DATA_DIR}"


# ─────────────────────────────────────────────────────────────────────────────
# Pre-download StarDist model weights (head node, internet)
# ─────────────────────────────────────────────────────────────────────────────

rule download_stardist_weights:
    output:
        touch(f"{DATA_DIR}/.stardist_weights"),
    localrule: True
    shell:
        f"""{PIXI} -c "
from stardist.models import StarDist2D
StarDist2D.from_pretrained('2D_versatile_fluo')
print('StarDist weights ready.')
"
"""


# ─────────────────────────────────────────────────────────────────────────────
# Batch-size scaling benchmarks
# ─────────────────────────────────────────────────────────────────────────────

rule bench_cellpose_batch_infer:
    input:  f"{DATA_DIR}/.downloaded"
    output: f"{RESULTS}/{HARDWARE}/cellpose/batch_scale_infer.csv"
    resources:
        gpu=1, cpus=slurm_res("cpus"), mem_mb=slurm_res("mem_mb"),
        runtime=slurm_res("time"),
    shell:
        f"""
        module use /apps/eb/el9/2025a/aarch64/modules/all 2>/dev/null || true
        module load CUDA/12.6.0 2>/dev/null || true
        {PIXI} benchmarks/cellpose/batch_scale.py \
            --hardware {HARDWARE} --mode infer \
            --batch-sizes {batch_size_str('cellpose')} \
            --n-iters {config['n_iters']['default']} \
            --warmup-iters {config['warmup_iters']} \
            --output-csv {{output}}
        """


rule bench_stardist_batch_infer:
    input:
        f"{DATA_DIR}/.downloaded",
        f"{DATA_DIR}/.stardist_weights",
    output: f"{RESULTS}/{HARDWARE}/stardist/batch_scale_infer.csv"
    resources:
        gpu=1, cpus=slurm_res("cpus"), mem_mb=slurm_res("mem_mb"),
        runtime=slurm_res("time"),
    shell:
        f"""
        module use /apps/eb/el9/2025a/aarch64/modules/all 2>/dev/null || true
        module load CUDA/12.6.0 2>/dev/null || true
        {PIXI} benchmarks/stardist/batch_scale.py \
            --hardware {HARDWARE} --mode infer \
            --batch-sizes {batch_size_str('stardist')} \
            --n-iters {config['n_iters']['default']} \
            --warmup-iters {config['warmup_iters']} \
            --output-csv {{output}}
        """


rule bench_noise2void_batch_train:
    input:  f"{DATA_DIR}/.downloaded"
    output: f"{RESULTS}/{HARDWARE}/noise2void/batch_scale_train.csv"
    resources:
        gpu=1, cpus=slurm_res("cpus"), mem_mb=slurm_res("mem_mb"),
        runtime=slurm_res("time"),
    shell:
        f"""
        module use /apps/eb/el9/2025a/aarch64/modules/all 2>/dev/null || true
        module load CUDA/12.6.0 2>/dev/null || true
        {PIXI} benchmarks/noise2void/batch_scale.py \
            --hardware {HARDWARE} --mode train \
            --batch-sizes {batch_size_str('noise2void')} \
            --n-iters {config['n_iters']['default']} \
            --warmup-iters {config['warmup_iters']} \
            --output-csv {{output}}
        """


rule bench_noise2void_batch_infer:
    input:  f"{DATA_DIR}/.downloaded"
    output: f"{RESULTS}/{HARDWARE}/noise2void/batch_scale_infer.csv"
    resources:
        gpu=1, cpus=slurm_res("cpus"), mem_mb=slurm_res("mem_mb"),
        runtime=slurm_res("time"),
    shell:
        f"""
        module use /apps/eb/el9/2025a/aarch64/modules/all 2>/dev/null || true
        module load CUDA/12.6.0 2>/dev/null || true
        {PIXI} benchmarks/noise2void/batch_scale.py \
            --hardware {HARDWARE} --mode infer \
            --batch-sizes {batch_size_str('noise2void')} \
            --n-iters {config['n_iters']['default']} \
            --warmup-iters {config['warmup_iters']} \
            --output-csv {{output}}
        """


rule bench_plantseg_batch_train:
    input:  f"{DATA_DIR}/.downloaded"
    output: f"{RESULTS}/{HARDWARE}/plantseg/batch_scale_train.csv"
    resources:
        gpu=1, cpus=slurm_res("cpus"), mem_mb=slurm_res("mem_mb"),
        runtime=slurm_res("time"),
    shell:
        f"""
        module use /apps/eb/el9/2025a/aarch64/modules/all 2>/dev/null || true
        module load CUDA/12.6.0 2>/dev/null || true
        {PIXI} benchmarks/plantseg/batch_scale.py \
            --hardware {HARDWARE} --mode train \
            --batch-sizes {batch_size_str('plantseg')} \
            --n-iters {config['n_iters']['plantseg']} \
            --warmup-iters {config['warmup_iters']} \
            --output-csv {{output}}
        """


rule bench_plantseg_batch_infer:
    input:  f"{DATA_DIR}/.downloaded"
    output: f"{RESULTS}/{HARDWARE}/plantseg/batch_scale_infer.csv"
    resources:
        gpu=1, cpus=slurm_res("cpus"), mem_mb=slurm_res("mem_mb"),
        runtime=slurm_res("time"),
    shell:
        f"""
        module use /apps/eb/el9/2025a/aarch64/modules/all 2>/dev/null || true
        module load CUDA/12.6.0 2>/dev/null || true
        {PIXI} benchmarks/plantseg/batch_scale.py \
            --hardware {HARDWARE} --mode infer \
            --batch-sizes {batch_size_str('plantseg')} \
            --n-iters {config['n_iters']['plantseg']} \
            --warmup-iters {config['warmup_iters']} \
            --output-csv {{output}}
        """


# ─────────────────────────────────────────────────────────────────────────────
# GPU-count scaling benchmarks  (torchrun for DDP)
# ─────────────────────────────────────────────────────────────────────────────

TORCHRUN = "pixi run --frozen torchrun"

rule bench_cellpose_gpu_infer:
    input:  f"{DATA_DIR}/.downloaded"
    output: f"{RESULTS}/{HARDWARE}/cellpose/gpu_scale_infer.csv"
    params:
        gpu_counts = GPU_COUNTS,
    resources:
        gpu=max(GPU_COUNTS), cpus=slurm_res("cpus"), mem_mb=slurm_res("mem_mb"),
        runtime=slurm_res("time"),
    run:
        import subprocess, os
        for n in params.gpu_counts:
            cmd = (
                f"module use /apps/eb/el9/2025a/aarch64/modules/all 2>/dev/null || true && "
                f"module load CUDA/12.6.0 2>/dev/null || true && "
                f"{TORCHRUN} --nproc_per_node={n} "
                f"benchmarks/cellpose/gpu_scale.py "
                f"--hardware {HARDWARE} --n-gpus {n} --batch-size 64 "
                f"--n-iters {config['n_iters']['default']} "
                f"--warmup-iters {config['warmup_iters']} "
                f"--output-csv {output[0]}"
            )
            subprocess.run(cmd, shell=True, check=True, executable="/bin/bash")


rule bench_noise2void_gpu_train:
    input:  f"{DATA_DIR}/.downloaded"
    output: f"{RESULTS}/{HARDWARE}/noise2void/gpu_scale_train.csv"
    params:
        gpu_counts = GPU_COUNTS,
    resources:
        gpu=max(GPU_COUNTS), cpus=slurm_res("cpus"), mem_mb=slurm_res("mem_mb"),
        runtime=slurm_res("time"),
    run:
        import subprocess
        for n in params.gpu_counts:
            cmd = (
                f"module use /apps/eb/el9/2025a/aarch64/modules/all 2>/dev/null || true && "
                f"module load CUDA/12.6.0 2>/dev/null || true && "
                f"{TORCHRUN} --nproc_per_node={n} "
                f"benchmarks/noise2void/gpu_scale.py "
                f"--hardware {HARDWARE} --mode train --batch-size 256 "
                f"--n-iters {config['n_iters']['default']} "
                f"--warmup-iters {config['warmup_iters']} "
                f"--output-csv {output[0]}"
            )
            subprocess.run(cmd, shell=True, check=True, executable="/bin/bash")


rule bench_plantseg_gpu_train:
    input:  f"{DATA_DIR}/.downloaded"
    output: f"{RESULTS}/{HARDWARE}/plantseg/gpu_scale_train.csv"
    params:
        gpu_counts = GPU_COUNTS,
    resources:
        gpu=max(GPU_COUNTS), cpus=slurm_res("cpus"), mem_mb=slurm_res("mem_mb"),
        runtime=slurm_res("time"),
    run:
        import subprocess
        for n in params.gpu_counts:
            cmd = (
                f"module use /apps/eb/el9/2025a/aarch64/modules/all 2>/dev/null || true && "
                f"module load CUDA/12.6.0 2>/dev/null || true && "
                f"{TORCHRUN} --nproc_per_node={n} "
                f"benchmarks/plantseg/gpu_scale.py "
                f"--hardware {HARDWARE} --mode train --batch-size 8 "
                f"--n-iters {config['n_iters']['plantseg']} "
                f"--warmup-iters {config['warmup_iters']} "
                f"--output-csv {output[0]}"
            )
            subprocess.run(cmd, shell=True, check=True, executable="/bin/bash")


rule bench_stardist_gpu_infer:
    input:
        f"{DATA_DIR}/.downloaded",
        f"{DATA_DIR}/.stardist_weights",
    output: f"{RESULTS}/{HARDWARE}/stardist/gpu_scale_infer.csv"
    params:
        gpu_counts = GPU_COUNTS,
    resources:
        gpu=max(GPU_COUNTS), cpus=slurm_res("cpus"), mem_mb=slurm_res("mem_mb"),
        runtime=slurm_res("time"),
    run:
        import subprocess
        for n in params.gpu_counts:
            cmd = (
                f"module use /apps/eb/el9/2025a/aarch64/modules/all 2>/dev/null || true && "
                f"module load CUDA/12.6.0 2>/dev/null || true && "
                f"{TORCHRUN} --nproc_per_node={n} "
                f"benchmarks/stardist/gpu_scale.py "
                f"--hardware {HARDWARE} --n-gpus {n} --batch-size 32 "
                f"--n-iters {config['n_iters']['default']} "
                f"--warmup-iters {config['warmup_iters']} "
                f"--output-csv {output[0]}"
            )
            subprocess.run(cmd, shell=True, check=True, executable="/bin/bash")
