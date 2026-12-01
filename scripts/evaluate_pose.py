# Evaluate predicted COCO keypoints against the supplied reference annotations.

import argparse
import json
import pickle
import sys
import time
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import torch

ROOT = Path(__file__).resolve().parents[1]

sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "starter"))

from cpr_data import subset_dir

from src.pose import (
    PoseEstimator,
    COCO_KEYPOINT_NAMES
)

from src.pose_metrics import evaluate_keypoints


# Define joint connections for drawing the pose overlay.
SKELETON = [
    (0, 1), (0, 2),
    (1, 3), (2, 4),
    (5, 6),
    (5, 7), (7, 9),
    (6, 8), (8, 10),
    (5, 11), (6, 12),
    (11, 12),
    (11, 13), (13, 15),
    (12, 14), (14, 16)
]


# Draw only joints and connections marked valid.
def draw_pose(image, points, valid, color):

    canvas = image.copy()

    for a, b in SKELETON:

        if valid[a] and valid[b]:

            p1 = tuple(points[a].astype(int))
            p2 = tuple(points[b].astype(int))

            cv2.line(canvas, p1, p2, color, 2)

    for i, point in enumerate(points):

        if valid[i]:

            cv2.circle(
                canvas,
                tuple(point.astype(int)),
                4, color, -1
            )

    return canvas


def save_visualization(
    image, predicted, reference,
    valid, detected, path
):

    prediction_valid = np.full(17, detected)

    left = draw_pose(
        image, predicted,
        prediction_valid, (0, 255, 0)
    )

    right = draw_pose(
        image, reference,
        valid, (255, 165, 0)
    )

    canvas = np.concatenate(
        [left, right], axis=1
    )

    canvas = cv2.cvtColor(
        canvas, cv2.COLOR_RGB2BGR
    )

    width = image.shape[1]

    for label, position in [
        ("Keypoint R-CNN", (15, 35)),
        ("AlphaPose reference", (width + 15, 35))
    ]:

        cv2.putText(
            canvas, label, position,
            cv2.FONT_HERSHEY_SIMPLEX,
            0.9, (0, 0, 0), 4
        )

        cv2.putText(
            canvas, label, position,
            cv2.FONT_HERSHEY_SIMPLEX,
            0.9, (255, 255, 255), 2
        )

    cv2.imwrite(str(path), canvas)


def main(args):

    assert torch.cuda.is_available()

    device = torch.device("cuda")
    subset = Path(subset_dir())

    print("GPU:", torch.cuda.get_device_name(0))

    with open(subset / "keypoints.pkl", "rb") as f:
        annotations = pickle.load(f)

    assert len(annotations) == 100

    if args.max_videos > 0:
        annotations = annotations[:args.max_videos]

    model = PoseEstimator().to(device).eval()

    dummy = torch.zeros(
        1, 3, 540, 960,
        dtype=torch.uint8,
        device=device
    )

    model(dummy)
    torch.cuda.synchronize()

    output_dir = (
        ROOT / "results" / f"pose_{args.run_name}"
    )

    output_dir.mkdir(parents=True, exist_ok=True)

    visual_dir = output_dir / "visualizations"
    visual_dir.mkdir(exist_ok=True)

    csv_path = output_dir / "per_frame.csv"

    rows = []

    if csv_path.exists():

        rows = pd.read_csv(csv_path).to_dict("records")

        print("Resuming with", len(rows), "frames")

    # Skip frames already recorded by an earlier evaluation run.
    completed = {
        (r["video"], int(r["frame_index"]))
        for r in rows
    }

    start = time.perf_counter()

    for video_idx, annotation in enumerate(annotations):

        video = annotation["frame_dir"]

        frames = sorted(
            (subset / video).glob("*.jpg")
        )

        assert len(frames) == annotation["total_frames"]

        if args.frames_per_video > 0:

            indices = np.linspace(
                0, len(frames) - 1,
                min(args.frames_per_video, len(frames)),
                dtype=int
            )

        else:
            indices = range(len(frames))

        for index in indices:

            index = int(index)

            if (video, index) in completed:
                continue

            image = cv2.imread(str(frames[index]))

            if image is None:
                raise IOError(f"Cannot read {frames[index]}")

            image = cv2.cvtColor(
                image, cv2.COLOR_BGR2RGB
            )

            tensor = (
                torch.from_numpy(image)
                .permute(2, 0, 1)
                .unsqueeze(0)
                .to(device)
            )

            torch.cuda.synchronize()
            # Time pose inference independently of metric calculations.
            inference_start = time.perf_counter()

            prediction = model(tensor)[0]

            torch.cuda.synchronize()

            elapsed = (
                time.perf_counter() - inference_start
            )

            predicted = (
                prediction["keypoints"].cpu().numpy()
            )

            reference = (
                annotation["keypoint"][0, index, :17]
                / 4.0
            )

            reference_scores = (
                annotation["keypoint_score"][0, index, :17]
            )

            # Compare corresponding joints using the reference validity mask.
            metrics = evaluate_keypoints(
                predicted,
                reference,
                reference_scores,
                detected=prediction["detected"],
                confidence_threshold=args.reference_confidence
            )

            row = {
                "video": video,
                "frame_index": index,
                "detected": int(prediction["detected"]),
                "detection_score": prediction["score"],
                "valid_count": metrics["valid_count"],
                "matched_count": metrics["matched_count"],
                "error_sum": metrics["error_sum"],
                "correct_10": metrics["correct_10"],
                "correct_20": metrics["correct_20"],
                "correct_50": metrics["correct_50"],
                "inference_ms": elapsed * 1000
            }

            for j, name in enumerate(COCO_KEYPOINT_NAMES):

                row[f"error_{name}"] = (
                    metrics["distances"][j]
                )

                row[f"valid_{name}"] = int(
                    metrics["valid"][j]
                )

            rows.append(row)
            completed.add((video, index))

            if video_idx < 10 and index == 0:

                save_visualization(
                    image,
                    predicted,
                    reference,
                    metrics["valid"],
                    prediction["detected"],
                    visual_dir / f"video_{video_idx:02d}.jpg"
                )

        # Save progress after every video.
        # Save progress after each video using a temporary file.
        temporary_path = csv_path.with_suffix(".tmp")

        pd.DataFrame(rows).to_csv(
            temporary_path, index=False
        )

        temporary_path.replace(csv_path)

        print(
            f"Video {video_idx + 1}/{len(annotations)} | "
            f"Frames: {len(rows)} | "
            f"Elapsed: {(time.perf_counter()-start)/60:.1f} min",
            flush=True
        )

    df = pd.DataFrame(rows)

    # Aggregate joint counts across frames for dataset-level metrics.
    valid_count = int(df["valid_count"].sum())
    matched_count = int(df["matched_count"].sum())

    assert valid_count > 0
    assert matched_count > 0

    summary = {
        "model": "keypointrcnn_resnet50_fpn",
        "gpu": torch.cuda.get_device_name(0),
        "videos": int(df["video"].nunique()),
        "frames": len(df),
        "reference_confidence": args.reference_confidence,
        "detection_rate": float(
            100 * df["detected"].mean()
        ),
        "eligible_joints": valid_count,
        "excluded_joints": 17 * len(df) - valid_count,
        "matched_joints": matched_count,
        "mean_keypoint_error": float(
            df["error_sum"].sum() / matched_count
        ),
        "pck_10": float(
            100 * df["correct_10"].sum() / valid_count
        ),
        "pck_20": float(
            100 * df["correct_20"].sum() / valid_count
        ),
        "pck_50": float(
            100 * df["correct_50"].sum() / valid_count
        ),
        "mean_inference_ms": float(
            df["inference_ms"].mean()
        )
    }

    # Collect separate accuracy statistics for each anatomical joint.
    joint_rows = []

    for name in COCO_KEYPOINT_NAMES:

        errors = df[f"error_{name}"]
        eligible = int(df[f"valid_{name}"].sum())

        joint_rows.append({
            "joint": name,
            "eligible": eligible,
            "matched": int(errors.notna().sum()),
            "mean_error": errors.mean(),
            "pck_20": (
                100 * (errors <= 20).sum() / eligible
                if eligible else np.nan
            )
        })

    pd.DataFrame(joint_rows).to_csv(
        output_dir / "per_joint.csv",
        index=False
    )

    with open(output_dir / "summary.json", "w") as f:
        json.dump(summary, f, indent=4)

    print("\n===== FINAL POSE RESULTS =====")
    print(json.dumps(summary, indent=4))
    print("\nPOSE EVALUATION COMPLETE!")


if __name__ == "__main__":

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--max-videos", type=int, default=0
    )

    parser.add_argument(
        "--frames-per-video", type=int, default=0
    )

    parser.add_argument(
        "--reference-confidence", type=float, default=0.3
    )

    parser.add_argument(
        "--run-name", required=True
    )

    main(parser.parse_args())
