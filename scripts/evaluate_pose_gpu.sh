#!/bin/bash -l
#$ -P cs541
#$ -N cpr_pose_eval
#$ -l gpus=1
#$ -l gpu_c=7.5
#$ -pe omp 4
#$ -l h_rt=02:00:00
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

python -u scripts/evaluate_pose.py \
    --max-videos 0 \
    --frames-per-video 0 \
    --reference-confidence 0.3 \
    --run-name full

echo "ALL POSE EVALUATION COMPLETE"
echo "End: $(date)"
