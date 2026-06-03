#!/bin/bash
# ─────────────────────────────────────────────────────────────────────────────
# One-time GH200 environment setup job.
# Runs on a GH200 aarch64 node and creates a Python venv at:
#   /well/kir/scratch/kir-fritzsche/bia_benchmark_data/venv_gh200
#
# All packages are installed offline from the wheel cache in:
#   /well/kir/scratch/kir-fritzsche/bia_benchmark_data/wheels_aarch64
#
# Submit with:
#   sbatch slurm/setup_gh200_env.sh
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

# Load aarch64 CUDA module
module use /apps/eb/el9/2025a/aarch64/modules/all
module load CUDA/12.6.0

# Use the aarch64 uv binary
export PATH=/apps/kir/eb/hpc-utils/aarch64:$PATH

echo "Python: $(python3 --version 2>/dev/null || echo 'not found via module')"
echo "uv: $(uv --version)"

# Create virtual environment
if [ ! -d "$VENV" ]; then
    echo "Creating venv at $VENV ..."
    uv venv "$VENV" --python 3.11
else
    echo "Venv already exists at $VENV"
fi

source "$VENV/bin/activate"
echo "Python in venv: $(python --version)"

# Install torch from local wheel cache first
echo "Installing torch from wheel cache ..."
TORCH_WHL=$(ls "$WHEEL_DIR"/torch-*.whl | head -1)
VISION_WHL=$(ls "$WHEEL_DIR"/torchvision-*.whl | head -1)
pip install --no-index --find-links "$WHEEL_DIR" "$TORCH_WHL" "$VISION_WHL"

# Verify CUDA
python -c "import torch; print('CUDA available:', torch.cuda.is_available()); print('GPU:', torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'n/a')"

# Install all other packages from wheel cache
echo "Installing BIA packages from wheel cache ..."
pip install --no-index --find-links "$WHEEL_DIR" \
    cellpose pandas matplotlib seaborn tqdm pyyaml scikit-image imageio tifffile requests pooch 2>&1 | tail -5

# Mark success
touch "$VENV/.setup_done"
echo "=== Setup complete ==="
