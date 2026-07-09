#!/bin/bash
# Submit 8-GPU and 16-GPU multi-node scaling benchmarks.
#
# GH200 (2 GPUs/node): 8 GPU = 4 nodes, 16 GPU = 8 nodes
# A100  (4 GPUs/node): 8 GPU = 2 nodes, 16 GPU = 4 nodes
#
# Usage:
#   bash slurm/submit_gpu_large.sh [--target gh200|a100] [--dry-run]

set -euo pipefail

TARGET=all  # gh200, a100, or all
DRY_RUN=false

while [[ $# -gt 0 ]]; do
    case $1 in
        --target)  TARGET="$2";  shift 2 ;;
        --dry-run) DRY_RUN=true; shift   ;;
        *) echo "Unknown arg: $1"; exit 1 ;;
    esac
done

PROJECT_DIR="$(cd "$(dirname "$0")/.." && pwd)"
LOGS="${PROJECT_DIR}/slurm_logs"
mkdir -p "$LOGS"

# ── GH200 config ──────────────────────────────────────────────────────────────
GH200_PARTITION=gpu_gh200_144gb
GH200_ACCOUNT=gpu_kir.prj
GH200_GPUS_PER_NODE=2
GH200_RESULTS="${PROJECT_DIR}/results/gh200"
GH200_VENV=/well/kir/scratch/kir-fritzsche/bia_benchmark_data/venv_gh200
GH200_TORCHRUN="${GH200_VENV}/bin/torchrun"
GH200_CPUS_PER_NODE=16
GH200_MEM=64G

GH200_SETUP="
module use /apps/eb/el9/2025a/aarch64/modules/all 2>/dev/null || true
module load CUDA/12.6.0 2>/dev/null || true
source ${GH200_VENV}/bin/activate
export PYTHONPATH=${PROJECT_DIR}:\$PYTHONPATH
"

# ── A100 config ───────────────────────────────────────────────────────────────
A100_PARTITION=gpu_a100_80gb
A100_ACCOUNT=gpu_kir.prj
A100_GPUS_PER_NODE=4
A100_RESULTS="${PROJECT_DIR}/results/a100_80gb"
A100_PIXI_ROOT=/gpfs3/well/kir-fritzsche/projects/GH200_bia_benchmark/.pixi/envs/default
A100_TORCHRUN="${A100_PIXI_ROOT}/bin/torchrun"
A100_CPUS_PER_NODE=16
A100_MEM=64G

A100_SETUP="
export LD_LIBRARY_PATH=${A100_PIXI_ROOT}/lib:\$LD_LIBRARY_PATH
export PYTHONPATH=${PROJECT_DIR}:\$PYTHONPATH
"

sbatch_or_echo() {
    if $DRY_RUN; then
        echo "[DRY RUN] $*"; return
    fi
    sbatch "$@"
}

# ── Multi-node torchrun wrapper ───────────────────────────────────────────────
# $1=N_NODES $2=GPUS_PER_NODE $3=SCRIPT $4=EXTRA_ARGS
# The srun idiom: one task per node, each task runs torchrun
make_multinode_cmd() {
    local SETUP_BLOCK="$1"
    local TORCHRUN="$2"
    local GPUS_PER_NODE="$3"
    local SCRIPT="$4"
    local EXTRA_ARGS="$5"

    cat <<HEREDOC
${SETUP_BLOCK}
export MASTER=\$(scontrol show hostnames "\$SLURM_NODELIST" | head -1)
export MASTER_PORT=\$((29500 + SLURM_JOB_ID % 1000))
srun bash -c '${TORCHRUN} \
    --nnodes=\$SLURM_NNODES \
    --nproc_per_node=${GPUS_PER_NODE} \
    --node_rank=\$SLURM_PROCID \
    --master_addr=\$MASTER \
    --master_port=\$MASTER_PORT \
    ${SCRIPT} ${EXTRA_ARGS}'
HEREDOC
}

# ── GH200 large GPU scaling ───────────────────────────────────────────────────
submit_gh200_gpu() {
    local MODEL=$1
    local MODE=$2
    local BS=$3
    local N_GPUS=$4   # 8 or 16
    local N_NODES=$(( N_GPUS / GH200_GPUS_PER_NODE ))
    local SCRIPT="${PROJECT_DIR}/benchmarks/${MODEL}/gpu_scale.py"
    local OUT="${GH200_RESULTS}/${MODEL}/gpu_scale_${MODE}.csv"
    mkdir -p "$(dirname "$OUT")"

    local EXTRA="--hardware gh200 --mode ${MODE} --n-gpus ${N_GPUS} \
--batch-size ${BS} --n-iters 10 --warmup-iters 3 --output-csv ${OUT}"
    local CMD
    CMD=$(make_multinode_cmd "$GH200_SETUP" "$GH200_TORCHRUN" \
          "$GH200_GPUS_PER_NODE" "$SCRIPT" "$EXTRA")

    sbatch_or_echo \
        --partition="$GH200_PARTITION" \
        --account="$GH200_ACCOUNT" \
        --nodes="$N_NODES" \
        --ntasks-per-node=1 \
        --gres="gpu:${GH200_GPUS_PER_NODE}" \
        --cpus-per-task="$GH200_CPUS_PER_NODE" \
        --mem="$GH200_MEM" \
        --time=02:00:00 \
        --output="${LOGS}/%j_${MODEL}_gpu${N_GPUS}_${MODE}_gh200.out" \
        --error="${LOGS}/%j_${MODEL}_gpu${N_GPUS}_${MODE}_gh200.err" \
        --job-name="${MODEL}_gh200_gpu${N_GPUS}" \
        --chdir="$PROJECT_DIR" \
        --wrap="$CMD"
}

# ── A100 large GPU scaling ────────────────────────────────────────────────────
submit_a100_gpu() {
    local MODEL=$1
    local MODE=$2
    local BS=$3
    local N_GPUS=$4   # 8 or 16
    local N_NODES=$(( N_GPUS / A100_GPUS_PER_NODE ))
    local SCRIPT="${PROJECT_DIR}/benchmarks/${MODEL}/gpu_scale.py"
    local OUT="${A100_RESULTS}/${MODEL}/gpu_scale_${MODE}.csv"
    mkdir -p "$(dirname "$OUT")"

    local EXTRA="--hardware a100_80gb --mode ${MODE} --n-gpus ${N_GPUS} \
--batch-size ${BS} --n-iters 10 --warmup-iters 3 --output-csv ${OUT}"
    local CMD
    CMD=$(make_multinode_cmd "$A100_SETUP" "$A100_TORCHRUN" \
          "$A100_GPUS_PER_NODE" "$SCRIPT" "$EXTRA")

    sbatch_or_echo \
        --partition="$A100_PARTITION" \
        --account="$A100_ACCOUNT" \
        --nodes="$N_NODES" \
        --ntasks-per-node=1 \
        --gres="gpu:${A100_GPUS_PER_NODE}" \
        --cpus-per-task="$A100_CPUS_PER_NODE" \
        --mem="$A100_MEM" \
        --time=02:00:00 \
        --output="${LOGS}/%j_${MODEL}_gpu${N_GPUS}_${MODE}_a100.out" \
        --error="${LOGS}/%j_${MODEL}_gpu${N_GPUS}_${MODE}_a100.err" \
        --job-name="${MODEL}_a100_gpu${N_GPUS}" \
        --chdir="$PROJECT_DIR" \
        --wrap="$CMD"
}

# ── Submission ─────────────────────────────────────────────────────────────────
echo "=== Large GPU scaling benchmark submission (target=$TARGET) ==="

if [[ "$TARGET" == "gh200" || "$TARGET" == "all" ]]; then
    echo "--- GH200: 8 and 16 GPUs ---"
    for N in 8 16; do
        submit_gh200_gpu cellpose   infer  64 $N
        submit_gh200_gpu stardist   infer  64 $N
        submit_gh200_gpu noise2void infer 256 $N
        submit_gh200_gpu noise2void train 256 $N
        submit_gh200_gpu plantseg   infer   8 $N
        submit_gh200_gpu plantseg   train   8 $N
    done
fi

if [[ "$TARGET" == "a100" || "$TARGET" == "all" ]]; then
    echo "--- A100: 8 and 16 GPUs ---"
    for N in 8 16; do
        submit_a100_gpu cellpose   infer  64 $N
        submit_a100_gpu stardist   infer  64 $N
        submit_a100_gpu noise2void infer 256 $N
        submit_a100_gpu noise2void train 256 $N
        submit_a100_gpu plantseg   infer   8 $N
        submit_a100_gpu plantseg   train   8 $N
    done
fi

echo ""
echo "Monitor: squeue -u \$USER"
echo "When done: pixi run python analysis/plot_results.py"
