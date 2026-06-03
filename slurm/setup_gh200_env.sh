#!/bin/bash
# ─────────────────────────────────────────────────────────────────────────────
# One-time GH200 environment setup job (aarch64, Rocky Linux 9).
# Creates Python 3.13 venv from offline wheel cache.
#
# Output: /well/kir/scratch/kir-fritzsche/bia_benchmark_data/venv_gh200
#
# Submit: sbatch slurm/setup_gh200_env.sh
# ─────────────────────────────────────────────────────────────────────────────
#SBATCH --partition=gpu_gh200_144gb
#SBATCH --account=gpu_kir.prj
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=00:30:00
#SBATCH --output=slurm_logs/%j_gh200_setup.out
#SBATCH --error=slurm_logs/%j_gh200_setup.err
#SBATCH --job-name=gh200_env_setup

set -euo pipefail

WHEEL_DIR=/well/kir/scratch/kir-fritzsche/bia_benchmark_data/wheels_aarch64
VENV=/well/kir/scratch/kir-fritzsche/bia_benchmark_data/venv_gh200
PROJECT=/gpfs3/well/kir-fritzsche/projects/GH200_bia_benchmark

echo "=== GH200 Environment Setup ==="
echo "Arch: $(uname -m)"
echo "Node: $(hostname)"

# ── Remove x86 mambaforge/conda from PATH so uv sees the right Python ────────
export PATH=$(echo "$PATH" | tr ':' '\n' | grep -v mambaforge | grep -v miniconda | grep -v anaconda | tr '\n' ':' | sed 's/:$//')
echo "Cleaned PATH"

# ── Load aarch64 CUDA and Python modules ─────────────────────────────────────
module use /apps/eb/el9/2025a/aarch64/modules/all
module load CUDA/12.6.0
module load Python/3.13.1-GCCcore-14.2.0
module load GCC/14.2.0   # needed to build fill-voids from source

# ── Use the aarch64 uv binary ─────────────────────────────────────────────────
export PATH=/apps/kir/eb/hpc-utils/aarch64:$PATH

echo "Python: $(python3 --version)"
echo "uv: $(uv --version)"

# ── Create venv using the loaded Python 3.13 ─────────────────────────────────
if [ -d "$VENV" ]; then
    echo "Removing existing venv ..."
    rm -rf "$VENV"
fi

echo "Creating venv at $VENV ..."
uv venv "$VENV" --python "$(which python3)"

echo "Venv Python: $($VENV/bin/python --version)"

# ── Install all packages using uv pip (no pip in venv needed) ────────────────
echo "Installing torch from wheel cache ..."
uv pip install --python "$VENV/bin/python" \
    --no-index --find-links "$WHEEL_DIR" \
    torch torchvision 2>&1 | tail -5

# ── Verify CUDA access ────────────────────────────────────────────────────────
$VENV/bin/python -c "
import torch
print('PyTorch version:', torch.__version__)
print('CUDA available:', torch.cuda.is_available())
if torch.cuda.is_available():
    print('GPU:', torch.cuda.get_device_name(0))
    print('GPU memory (GB):', round(torch.cuda.get_device_properties(0).total_memory / 1e9, 1))
"

# ── Install remaining packages ────────────────────────────────────────────────
echo "Building fill-voids from source (no aarch64 binary wheel) ..."
uv pip install --python "$VENV/bin/python" \
    --find-links "$WHEEL_DIR" \
    --no-binary fill-voids \
    fill-voids 2>&1 | tail -5

echo "Installing BIA packages from wheel cache ..."
uv pip install --python "$VENV/bin/python" \
    --no-index --find-links "$WHEEL_DIR" \
    cellpose pandas matplotlib seaborn tqdm pyyaml \
    scikit-image imageio tifffile requests pooch 2>&1 | tail -5

# ── Quick sanity check ────────────────────────────────────────────────────────
$VENV/bin/python -c "
import sys, torch, numpy, cellpose, pandas, matplotlib
sys.path.insert(0, '$PROJECT')
from benchmarks.noise2void.n2v_model import N2VUNet
from benchmarks.plantseg.unet3d import PlantSegUNet3D
from benchmarks.stardist.stardist_torch import StarDistTorch
print('All BIA model imports OK')
"

touch "$VENV/.setup_done"
echo "=== Setup complete ==="
