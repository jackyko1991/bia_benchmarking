#!/bin/bash
# Submit all GH200 benchmark jobs (no setup dependency).
# Run this AFTER setup_gh200_env.sh has COMPLETED.
set -euo pipefail

PROJECT_DIR=/gpfs3/well/kir-fritzsche/projects/GH200_bia_benchmark
RESULTS=${PROJECT_DIR}/results/gh200
LOGS=${PROJECT_DIR}/slurm_logs
VENV=/well/kir/scratch/kir-fritzsche/bia_benchmark_data/venv_gh200
PYTHON="${VENV}/bin/python"
TORCHRUN="${VENV}/bin/torchrun"

PARTITION=gpu_gh200_144gb
ACCOUNT=gpu_kir.prj
CPUS=16; MEM=64G; TIME=02:00:00

GH200_HEADER="module use /apps/eb/el9/2025a/aarch64/modules/all 2>/dev/null || true; module load CUDA/12.6.0 2>/dev/null || true; module load Python/3.13.1-GCCcore-14.2.0 2>/dev/null || true; export PATH=\$(echo \"\$PATH\" | tr ':' '\\n' | grep -v mambaforge | tr '\\n' ':'); export PYTHONPATH=${PROJECT_DIR}:\$PYTHONPATH; export MASTER_PORT=\$((29500 + SLURM_JOB_ID % 1000))"

submit_batch() {
    local MODEL=$1 MODE=$2 SIZES=$3 NITERS=${4:-10}
    local OUT="${RESULTS}/${MODEL}/batch_scale_${MODE}.csv"
    mkdir -p "$(dirname "$OUT")"
    sbatch --partition=$PARTITION --account=$ACCOUNT --gres=gpu:1 \
        --cpus-per-task=$CPUS --mem=$MEM --time=$TIME \
        --output="${LOGS}/%j_${MODEL}_batch_${MODE}.out" \
        --error="${LOGS}/%j_${MODEL}_batch_${MODE}.err" \
        --job-name="${MODEL}_batch_${MODE}" --chdir="$PROJECT_DIR" \
        --wrap="${GH200_HEADER} && $PYTHON benchmarks/${MODEL}/batch_scale.py --hardware gh200 --mode $MODE --batch-sizes $SIZES --n-iters $NITERS --warmup-iters 3 --output-csv $OUT"
}

submit_gpu() {
    local MODEL=$1 MODE=$2 BS=${3:-64}
    local OUT="${RESULTS}/${MODEL}/gpu_scale_${MODE}.csv"
    mkdir -p "$(dirname "$OUT")"
    for N in 1 2; do
        sbatch --partition=$PARTITION --account=$ACCOUNT --gres=gpu:${N} \
            --cpus-per-task=$CPUS --mem=$MEM --time=$TIME \
            --output="${LOGS}/%j_${MODEL}_gpu${N}_${MODE}.out" \
            --error="${LOGS}/%j_${MODEL}_gpu${N}_${MODE}.err" \
            --job-name="${MODEL}_gpu${N}_${MODE}" --chdir="$PROJECT_DIR" \
            --wrap="${GH200_HEADER} && $TORCHRUN --nproc_per_node=${N} benchmarks/${MODEL}/gpu_scale.py --hardware gh200 --mode $MODE --n-gpus $N --batch-size $BS --n-iters 10 --warmup-iters 3 --output-csv $OUT"
    done
}

echo "=== GH200 Benchmark Submission (post-setup) ==="
submit_batch cellpose   infer "1,2,4,8,16,32,64,128,256"       10
submit_batch stardist   infer "1,2,4,8,16,32,64,128,256"       10
submit_batch noise2void train "1,2,4,8,16,32,64,128,256,512,1024" 10
submit_batch noise2void infer "1,2,4,8,16,32,64,128,256,512,1024" 10
submit_batch plantseg   train "1,2,4,8,16,32" 5
submit_batch plantseg   infer "1,2,4,8,16,32" 5
submit_gpu   cellpose   infer 64
submit_gpu   noise2void train 256
submit_gpu   noise2void infer 256
submit_gpu   plantseg   train 8
submit_gpu   plantseg   infer 8
submit_gpu   stardist   infer 64
echo "Done."
