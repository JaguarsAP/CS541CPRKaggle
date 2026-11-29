#!/bin/bash -l
#$ -P cs541
#$ -N cpr_video_test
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
import torch
import torch.nn as nn
import torchvision

from torchvision.models.video import (
    r2plus1d_18,
    R2Plus1D_18_Weights
)

assert torch.cuda.is_available()

device = torch.device("cuda")

print("PyTorch:", torch.__version__)
print("Torchvision:", torchvision.__version__)
print("GPU:", torch.cuda.get_device_name(0))

props = torch.cuda.get_device_properties(0)

print("GPU memory:", props.total_memory / 1024**3, "GiB")

weights = R2Plus1D_18_Weights.DEFAULT

print("Loading pretrained model...")

model = r2plus1d_18(weights=weights)

print("Pretrained transforms:", weights.transforms())

model.fc = nn.Linear(model.fc.in_features, 13)

model = model.to(device)
model.train()

print("Parameters:", sum(
    p.numel() for p in model.parameters()
))

optimizer = torch.optim.AdamW(
    model.parameters(), lr=1e-4
)

criterion = nn.BCEWithLogitsLoss()

# Video model input: [B, C, T, H, W]
x = torch.randn(4, 3, 32, 112, 112, device=device)

y = torch.randint(
    0, 2, (4, 13), device=device
).float()

scaler = torch.amp.GradScaler("cuda")

torch.cuda.reset_peak_memory_stats()

optimizer.zero_grad(set_to_none=True)

with torch.autocast("cuda", dtype=torch.float16):

    logits = model(x)
    loss = criterion(logits, y)

scaler.scale(loss).backward()
scaler.step(optimizer)
scaler.update()

torch.cuda.synchronize()

assert logits.shape == (4, 13)
assert torch.isfinite(loss)

print("Input shape:", x.shape)
print("Output shape:", logits.shape)
print("Loss:", loss.item())

print(
    "Peak allocated memory:",
    torch.cuda.max_memory_allocated() / 1024**3,
    "GiB"
)

print(
    "Peak reserved memory:",
    torch.cuda.max_memory_reserved() / 1024**3,
    "GiB"
)

print("VIDEO MODEL TRAINING TEST PASSED!")
PY
