#!/bin/bash -l
#$ -P cs541
#$ -N cpr_flow_eval
#$ -l gpus=1
#$ -l gpu_c=7.5
#$ -pe omp 4
#$ -l h_rt=04:00:00
#$ -cwd
#$ -j y

set -e

module load miniconda academic-ml/fall-2026
conda activate fall-2026-pyt

export TORCH_HOME=/projectnb/cs541/students/$USER/.cache/torch
export OMP_NUM_THREADS=4
export MKL_NUM_THREADS=4

cd /projectnb/cs541/students/$USER/CS541CPRKaggle

echo "Job ID: $JOB_ID"
echo "Start: $(date)"

echo "===== PILOT EVALUATION ====="

python -u scripts/evaluate_flow.py \
    --model large \
    --max-videos 3 \
    --pairs-per-video 16 \
    --run-name large_pilot

echo "===== FULL EVALUATION ====="

python -u scripts/evaluate_flow.py \
    --model large \
    --max-videos 0 \
    --pairs-per-video 0 \
    --run-name large_full

echo "ALL FLOW EVALUATION COMPLETE"
echo "End: $(date)"
