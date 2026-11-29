#!/bin/bash -l
#$ -P cs541
#$ -N cpr_flow_test
#$ -l gpus=1
#$ -l gpu_c=7.5
#$ -pe omp 4
#$ -l h_rt=00:30:00
#$ -cwd
#$ -j y

set -e

module load miniconda academic-ml/fall-2026
conda activate fall-2026-pyt

export TORCH_HOME=/projectnb/cs541/students/$USER/.cache/torch
export OMP_NUM_THREADS=4
export MKL_NUM_THREADS=4

mkdir -p "$TORCH_HOME"

cd /projectnb/cs541/students/$USER/CS541CPRKaggle

python -u - <<'PY'
import time
import torch

from src.optical_flow import OpticalFlowEstimator

assert torch.cuda.is_available()

device = torch.device("cuda")

print("GPU:", torch.cuda.get_device_name(0))

for model_name in ["large", "small"]:

    print("\nTesting RAFT:", model_name)

    model = OpticalFlowEstimator(
        model_name=model_name
    ).to(device).eval()

    print("Parameters:", sum(
        p.numel() for p in model.parameters()
    ))

    frame1 = torch.randint(
        0, 256,
        (1, 3, 540, 960),
        dtype=torch.uint8,
        device=device
    )

    frame2 = torch.roll(
        frame1,
        shifts=4,
        dims=-1
    )

    # Warm up the GPU.
    flow = model(frame1, frame2)
    torch.cuda.synchronize()

    torch.cuda.reset_peak_memory_stats()

    start = time.perf_counter()

    for _ in range(3):
        flow = model(frame1, frame2)

    torch.cuda.synchronize()

    elapsed = (time.perf_counter() - start) / 3

    assert flow.shape == (1, 2, 540, 960)
    assert torch.isfinite(flow).all()

    print("Flow shape:", flow.shape)
    print("Seconds per pair:", elapsed)

    print(
        "Mean horizontal flow:",
        flow[:, 0, 16:-16, 16:-16].mean().item()
    )

    print(
        "Peak GPU memory (GiB):",
        torch.cuda.max_memory_allocated() / 1024**3
    )

    del model, flow, frame1, frame2
    torch.cuda.empty_cache()

print("\nALL OPTICAL FLOW TESTS PASSED!")
PY
