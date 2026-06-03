#!/bin/bash
# Submit all GH200 batch-scaling and GPU-scaling benchmarks.
# Run this from the project root on the head node.
#
# Usage: bash slurm/submit_gh200.sh [--dry-run]

set -euo pipefail

DRY_RUN=false
[[ "${1:-}" == "--dry-run" ]] && DRY_RUN=true

PROJECT_DIR="$(cd "$(dirname "$0")/.." && pwd)"
RESULTS="${PROJECT_DIR}/results/gh200"
LOGS="${PROJECT_DIR}/slurm_logs"
mkdir -p "$LOGS"

VENV=/well/kir/scratch/kir-fritzsche/bia_benchmark_data/venv_gh200
PYTHON="${VENV}/bin/python"
TORCHRUN="${VENV}/bin/torchrun"

PARTITION=gpu_gh200_144gb
ACCOUNT=gpu_kir.prj
CPUS=16
MEM=64G
TIME=02:00:00

# GH200 (aarch64) module and venv activation header for each job
GH200_HEADER="
module use /apps/eb/el9/2025a/aarch64/modules/all 2>/dev/null || true
module load CUDA/12.6.0 2>/dev/null || true
source ${VENV}/bin/activate
export PYTHONPATH=${PROJECT_DIR}:\$PYTHONPATH
"

sbatch_or_echo() {
    if $DRY_RUN; then
        echo "[DRY RUN] Would submit: $*"
    else
        sbatch "$@"
    fi
}

submit_batch_scale() {
    local MODEL=$1
    local MODE=$2
    local BATCH_SIZES=$3
    local N_ITERS=${4:-10}
    local SCRIPT="${PROJECT_DIR}/benchmarks/${MODEL}/batch_scale.py"
    local OUT="${RESULTS}/${MODEL}/batch_scale_${MODE}.csv"
    mkdir -p "$(dirname "$OUT")"

    sbatch_or_echo \
        --partition="$PARTITION" \
        --account="$ACCOUNT" \
        --gres=gpu:1 \
        --cpus-per-task="$CPUS" \
        --mem="$MEM" \
        --time="$TIME" \
        --output="${LOGS}/%j_${MODEL}_batch_${MODE}.out" \
        --error="${LOGS}/%j_${MODEL}_batch_${MODE}.err" \
        --job-name="${MODEL}_batch_${MODE}" \
        --chdir="$PROJECT_DIR" \
        --wrap="${GH200_HEADER}
$PYTHON $SCRIPT \
    --hardware gh200 --mode $MODE \
    --batch-sizes $BATCH_SIZES \
    --n-iters $N_ITERS --warmup-iters 3 \
    --output-csv $OUT"
}

submit_gpu_scale() {
    local MODEL=$1
    local MODE=$2
    local SCRIPT="${PROJECT_DIR}/benchmarks/${MODEL}/gpu_scale.py"
    local OUT="${RESULTS}/${MODEL}/gpu_scale_${MODE}.csv"
    local BATCH_SIZE=${3:-64}
    mkdir -p "$(dirname "$OUT")"

    for N_GPUS in 1 2; do
        sbatch_or_echo \
            --partition="$PARTITION" \
            --account="$ACCOUNT" \
            --gres=gpu:${N_GPUS} \
            --cpus-per-task="$CPUS" \
            --mem="$MEM" \
            --time="$TIME" \
            --output="${LOGS}/%j_${MODEL}_gpu${N_GPUS}_${MODE}.out" \
            --error="${LOGS}/%j_${MODEL}_gpu${N_GPUS}_${MODE}.err" \
            --job-name="${MODEL}_gpu${N_GPUS}_${MODE}" \
            --chdir="$PROJECT_DIR" \
            --wrap="${GH200_HEADER}
$TORCHRUN --nproc_per_node=${N_GPUS} $SCRIPT \
    --hardware gh200 --mode $MODE --n-gpus $N_GPUS \
    --batch-size $BATCH_SIZE \
    --n-iters 10 --warmup-iters 3 \
    --output-csv $OUT"
    done
}

echo "=== GH200 Benchmark Submission ==="
echo "Project: $PROJECT_DIR"
echo ""

# ── Step 1: Data download (local, no SLURM) ─────────────────────────────────
echo ">>> Ensuring data is downloaded …"
if [[ ! -f "/well/kir/scratch/kir-fritzsche/bia_benchmark_data/.downloaded" ]]; then
    $DRY_RUN || (cd "$PROJECT_DIR" && pixi run python data/download_datasets.py)
fi

# ── Step 2: Check venv is ready ─────────────────────────────────────────────
if [[ ! -f "${VENV}/.setup_done" ]]; then
    echo ">>> GH200 venv not found – submitting setup job first …"
    chmod +x "${PROJECT_DIR}/slurm/setup_gh200_env.sh"
    SETUP_JOB=$(sbatch --parsable "${PROJECT_DIR}/slurm/setup_gh200_env.sh")
    echo "    Setup job: $SETUP_JOB"
    DEPEND="--dependency=afterok:${SETUP_JOB}"
else
    DEPEND=""
    echo ">>> GH200 venv ready."
fi

# ── Step 3: Batch-scaling ────────────────────────────────────────────────────
echo ">>> Submitting batch-scaling jobs …"
submit_batch_scale cellpose   infer "1,2,4,8,16,32,64,128,256" 10
submit_batch_scale stardist   infer "1,2,4,8,16,32,64,128,256" 10
submit_batch_scale noise2void train "1,2,4,8,16,32,64,128,256,512,1024" 10
submit_batch_scale noise2void infer "1,2,4,8,16,32,64,128,256,512,1024" 10
submit_batch_scale plantseg   train "1,2,4,8,16,32" 5
submit_batch_scale plantseg   infer "1,2,4,8,16,32" 5

# ── Step 4: GPU-count scaling ─────────────────────────────────────────────────
echo ">>> Submitting GPU-scaling jobs …"
submit_gpu_scale cellpose   infer 64
submit_gpu_scale noise2void train 256
submit_gpu_scale noise2void infer 256
submit_gpu_scale plantseg   train 8
submit_gpu_scale plantseg   infer 8
submit_gpu_scale stardist   infer 64

echo ""
echo "All jobs submitted. Monitor with: squeue -u \$USER"
echo "Plot results after completion: pixi run plot"
