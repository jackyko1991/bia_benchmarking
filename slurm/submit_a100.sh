#!/bin/bash
# Submit A100 comparison benchmarks. Identical logic to submit_gh200.sh
# but targets a100_40gb or a100_80gb partition.
#
# Usage: bash slurm/submit_a100.sh [--partition gpu_a100_80gb] [--dry-run]

set -euo pipefail

PARTITION=gpu_a100_80gb
DRY_RUN=false

while [[ $# -gt 0 ]]; do
    case $1 in
        --partition) PARTITION="$2"; shift 2 ;;
        --dry-run)   DRY_RUN=true; shift ;;
        *) echo "Unknown arg: $1"; exit 1 ;;
    esac
done

# Derive hardware tag from partition name
HARDWARE=$(echo "$PARTITION" | sed 's/gpu_//')    # e.g. a100_80gb

PROJECT_DIR="$(cd "$(dirname "$0")/.." && pwd)"
RESULTS="${PROJECT_DIR}/results/${HARDWARE}"
LOGS="${PROJECT_DIR}/slurm_logs"
mkdir -p "$LOGS"

PIXI_ROOT=/gpfs3/well/kir-fritzsche/projects/GH200_bia_benchmark/.pixi/envs/default
PYTHON="${PIXI_ROOT}/bin/python"
TORCHRUN="${PIXI_ROOT}/bin/torchrun"

ACCOUNT=gpu_kir.prj
CPUS=8
MEM=32G
TIME=02:00:00

# x86 A100 nodes – use pixi env with correct libstdc++
MODULE_SETUP="export LD_LIBRARY_PATH=${PIXI_ROOT}/lib:\$LD_LIBRARY_PATH; export PYTHONPATH=${PROJECT_DIR}:\$PYTHONPATH"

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
    local SCRIPT="benchmarks/${MODEL}/batch_scale.py"
    local OUT="${RESULTS}/${MODEL}/batch_scale_${MODE}.csv"
    mkdir -p "$(dirname "$OUT")"

    sbatch_or_echo \
        --partition="$PARTITION" \
        --account="$ACCOUNT" \
        --gres=gpu:1 \
        --cpus-per-task="$CPUS" \
        --mem="$MEM" \
        --time="$TIME" \
        --output="${LOGS}/%j_${MODEL}_batch_${MODE}_${HARDWARE}.out" \
        --error="${LOGS}/%j_${MODEL}_batch_${MODE}_${HARDWARE}.err" \
        --job-name="${MODEL}_${HARDWARE}_batch" \
        --chdir="$PROJECT_DIR" \
        --wrap="$MODULE_SETUP && $PYTHON $SCRIPT \
            --hardware $HARDWARE --mode $MODE \
            --batch-sizes $BATCH_SIZES \
            --n-iters $N_ITERS --warmup-iters 3 \
            --output-csv $OUT"
}

submit_gpu_scale() {
    local MODEL=$1
    local MODE=$2
    local BATCH_SIZE=${3:-64}
    local SCRIPT="benchmarks/${MODEL}/gpu_scale.py"
    local OUT="${RESULTS}/${MODEL}/gpu_scale_${MODE}.csv"
    mkdir -p "$(dirname "$OUT")"

    for N_GPUS in 1 2; do
        sbatch_or_echo \
            --partition="$PARTITION" \
            --account="$ACCOUNT" \
            --gres=gpu:${N_GPUS} \
            --cpus-per-task="$CPUS" \
            --mem="$MEM" \
            --time="$TIME" \
            --output="${LOGS}/%j_${MODEL}_gpu${N_GPUS}_${HARDWARE}.out" \
            --error="${LOGS}/%j_${MODEL}_gpu${N_GPUS}_${HARDWARE}.err" \
            --job-name="${MODEL}_${HARDWARE}_gpu${N_GPUS}" \
            --chdir="$PROJECT_DIR" \
            --wrap="$MODULE_SETUP && $TORCHRUN --nproc_per_node=${N_GPUS} $SCRIPT \
                --hardware $HARDWARE --mode $MODE --n-gpus $N_GPUS \
                --batch-size $BATCH_SIZE \
                --n-iters 10 --warmup-iters 3 \
                --output-csv $OUT"
    done
}

echo "=== A100 Benchmark Submission (partition: $PARTITION, hw tag: $HARDWARE) ==="
echo ""

echo ">>> Submitting batch-scaling jobs …"
submit_batch_scale cellpose   infer "1,2,4,8,16,32,64,128,256" 10
submit_batch_scale stardist   infer "1,2,4,8,16,32,64,128"     10
submit_batch_scale noise2void train "1,2,4,8,16,32,64,128,256,512" 10
submit_batch_scale noise2void infer "1,2,4,8,16,32,64,128,256,512" 10
submit_batch_scale plantseg   train "1,2,4,8,16,32" 5
submit_batch_scale plantseg   infer "1,2,4,8,16,32" 5

echo ">>> Submitting GPU-scaling jobs …"
submit_gpu_scale cellpose   infer 64
submit_gpu_scale noise2void train 256
submit_gpu_scale plantseg   train 8
submit_gpu_scale stardist   infer 32

echo ""
echo "All jobs submitted. Monitor: squeue -u \$USER"
