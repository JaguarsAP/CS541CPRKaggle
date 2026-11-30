#!/bin/bash -l
#$ -P cs541
#$ -N cpr_fusion
#$ -l gpus=1
#$ -l gpu_c=7.5
#$ -pe omp 4
#$ -l h_rt=02:00:00
#$ -cwd
#$ -j y

set -e

module load miniconda academic-ml/fall-2026
conda activate fall-2026-pyt

export OMP_NUM_THREADS=4
export MKL_NUM_THREADS=4

cd /projectnb/cs541/students/$USER/CS541CPRKaggle

echo "Job ID: $JOB_ID"
echo "Start: $(date)"

python -c "import torch; assert torch.cuda.is_available(); print(torch.cuda.get_device_name(0))"

python -u scripts/verify_multimodal.py

for MODEL in \
    rgb \
    flow \
    pose \
    rgb_flow \
    rgb_pose \
    flow_pose \
    rgb_flow_pose
do

    echo "===== TRAINING $MODEL ====="

    python -u scripts/train_fusion.py \
        --model "$MODEL" \
        --epochs 100 \
        --batch-size 32 \
        --lr 0.001 \
        --patience 15 \
        --seed 42

done

echo "ALL FUSION EXPERIMENTS COMPLETE!"
echo "End: $(date)"
