#!/bin/bash -l
#$ -P cs541
#$ -N cpr_multimodal
#$ -l gpus=1
#$ -l gpu_c=7.5
#$ -pe omp 4
#$ -l h_rt=08:00:00
#$ -cwd
#$ -j y

set -e

module load miniconda academic-ml/fall-2026
conda activate fall-2026-pyt

export TORCH_HOME=/projectnb/cs541/students/$USER/.cache/torch
export HF_HOME=/projectnb/cs541/students/$USER/.cache/huggingface
export OMP_NUM_THREADS=4
export MKL_NUM_THREADS=4

cd /projectnb/cs541/students/$USER/CS541CPRKaggle

echo "Job ID: $JOB_ID"
echo "Start: $(date)"

echo "===== PILOT EXTRACTION ====="

python -u scripts/extract_multimodal.py \
    --split train \
    --limit 10 \
    --batch-size 4

echo "===== FULL EXTRACTION ====="

for SPLIT in train val test
do
    echo "Processing $SPLIT"

    python -u scripts/extract_multimodal.py \
        --split "$SPLIT" \
        --batch-size 4
done

echo "ALL MULTIMODAL FEATURES COMPLETE!"
echo "End: $(date)"
