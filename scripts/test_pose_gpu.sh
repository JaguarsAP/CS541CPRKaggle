#!/bin/bash -l
#$ -P cs541
#$ -N cpr_pose_test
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
import pickle
from pathlib import Path

import cv2
import numpy as np
import torch

from src.pose import PoseEstimator
from src.pose_metrics import evaluate_keypoints

assert torch.cuda.is_available()

device = torch.device("cuda")

print("GPU:", torch.cuda.get_device_name(0))

subset = Path(
    "/projectnb/cs541/materials/"
    "cpr_challenge/flow_pose_subset"
)

with open(subset / "keypoints.pkl", "rb") as f:
    annotations = pickle.load(f)

print("Reference videos:", len(annotations))

print("Loading pretrained Keypoint R-CNN...")

model = PoseEstimator().to(device).eval()

print("Parameters:", sum(
    p.numel() for p in model.parameters()
))

total_frames = 0
detected_frames = 0
total_time = 0
total_error = 0
matched_joints = 0
valid_joints = 0
correct_20 = 0

# Test three frames from each of five videos.
for annotation in annotations[:5]:

    directory = subset / annotation["frame_dir"]

    frames = sorted(directory.glob("*.jpg"))

    assert len(frames) == annotation["total_frames"]

    indices = np.linspace(
        0, len(frames) - 1, 3, dtype=int
    )

    print("\nVideo:", annotation["frame_dir"])

    for index in indices:

        image = cv2.imread(str(frames[index]))

        assert image is not None

        image = cv2.cvtColor(
            image, cv2.COLOR_BGR2RGB
        )

        tensor = (
            torch.from_numpy(image)
            .permute(2, 0, 1)
            .unsqueeze(0)
            .to(device)
        )

        # Warmup before measuring the first frame.
        if total_frames == 0:
            model(tensor)
            torch.cuda.synchronize()
            torch.cuda.reset_peak_memory_stats()

        torch.cuda.synchronize()

        start = time.perf_counter()

        prediction = model(tensor)[0]

        torch.cuda.synchronize()

        elapsed = time.perf_counter() - start

        predicted = (
            prediction["keypoints"].cpu().numpy()
        )

        # Reference coordinates use original resolution.
        reference = (
            annotation["keypoint"][0, index, :17] / 4.0
        )

        reference_scores = (
            annotation["keypoint_score"][0, index, :17]
        )

        assert predicted.shape == (17, 2)
        assert np.isfinite(predicted).all()

        metrics = evaluate_keypoints(
            predicted,
            reference,
            reference_scores,
            detected=prediction["detected"]
        )

        total_frames += 1
        detected_frames += int(prediction["detected"])
        total_time += elapsed

        total_error += metrics["error_sum"]
        matched_joints += metrics["matched_count"]
        valid_joints += metrics["valid_count"]
        correct_20 += metrics["correct_20"]

        print(
            f"Frame {index:4d} | "
            f"Detected: {prediction['detected']} | "
            f"Score: {prediction['score']:.3f} | "
            f"Time: {elapsed * 1000:.2f} ms"
        )

print("\n===== POSE DIAGNOSTIC RESULTS =====")

print("Frames:", total_frames)
print("Detected frames:", detected_frames)

print(
    "Detection rate:",
    100 * detected_frames / total_frames
)

print(
    "Mean inference time (ms):",
    1000 * total_time / total_frames
)

print(
    "Mean keypoint error (px):",
    total_error / max(matched_joints, 1)
    if matched_joints else float("nan")
)

print("Eligible reference joints:", valid_joints)
print("Matched joints:", matched_joints)

print(
    "PCK@20 (%):",
    100 * correct_20 / valid_joints
    if valid_joints else float("nan")
)

print(
    "Peak GPU memory (GiB):",
    torch.cuda.max_memory_allocated() / 1024**3
)

print("\nPOSE MODEL DIAGNOSTIC COMPLETE!")
PY
