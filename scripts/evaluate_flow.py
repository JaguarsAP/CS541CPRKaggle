# Evaluate RAFT against reference flow and a zero-motion baseline.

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
from src.optical_flow import OpticalFlowEstimator
from src.flow_metrics import (
    decode_reference_flow,
    endpoint_error,
    outlier_rate,
    moving_pixel_epe,
    photometric_error
)

from torchvision.utils import flow_to_image


# Load an image and convert OpenCV channel ordering for RGB inference.
def read_rgb(path):

    image = cv2.imread(str(path))

    if image is None:
        raise IOError(f"Cannot read {path}")

    return cv2.cvtColor(image, cv2.COLOR_BGR2RGB)


def to_tensor(image, device):

    return (
        torch.from_numpy(image)
        .permute(2, 0, 1)
        .unsqueeze(0)
        .to(device)
    )


# Build a side-by-side visual comparison of frames and flow fields.
def save_visualization(
    frame1, frame2, predicted, reference, path
):

    def color_flow(flow):

        tensor = torch.from_numpy(
            flow.astype(np.float32)
        ).permute(2, 0, 1)

        return (
            flow_to_image(tensor)
            .permute(1, 2, 0)
            .numpy()
        )

    top = np.concatenate(
        [frame1, frame2], axis=1
    )

    bottom = np.concatenate(
        [
            color_flow(np.clip(predicted, -20, 20)),
            color_flow(reference)
        ],
        axis=1
    )

    canvas = np.concatenate(
        [top, bottom], axis=0
    )

    canvas = cv2.cvtColor(
        canvas, cv2.COLOR_RGB2BGR
    )

    h, w = frame1.shape[:2]

    labels = [
        ("Frame k", (15, 35)),
        ("Frame k+1", (w + 15, 35)),
        ("RAFT", (15, h + 35)),
        ("TV-L1 reference", (w + 15, h + 35))
    ]

    for label, position in labels:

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
    print("Subset:", subset)
    print("Model:", args.model)

    with open(subset / "keypoints.pkl", "rb") as f:
        annotations = pickle.load(f)

    assert len(annotations) == 100

    if args.max_videos > 0:
        annotations = annotations[:args.max_videos]

    model = OpticalFlowEstimator(
        model_name=args.model
    ).to(device).eval()

    # GPU warmup, excluded from timing.
    dummy = torch.zeros(
        1, 3, 540, 960,
        dtype=torch.uint8,
        device=device
    )

    model(dummy, dummy)
    torch.cuda.synchronize()

    output_dir = (
        ROOT / "results" / f"flow_{args.run_name}"
    )

    output_dir.mkdir(parents=True, exist_ok=True)

    visual_dir = output_dir / "visualizations"
    visual_dir.mkdir(exist_ok=True)

    csv_path = output_dir / "per_pair.csv"

    # Resume from completed frame pairs.
    rows = []

    if csv_path.exists():

        rows = pd.read_csv(csv_path).to_dict("records")

        print("Resuming with", len(rows), "pairs")

    # Track processed video/frame pairs so interrupted runs can resume.
    completed = {
        (r["video"], int(r["pair_index"]))
        for r in rows
    }

    start = time.perf_counter()

    for video_idx, annotation in enumerate(annotations):

        video = annotation["frame_dir"]

        rgb_dir = subset / video

        flow_dir = (
            rgb_dir.parent / ("of" + rgb_dir.name)
        )

        frames = sorted(rgb_dir.glob("*.jpg"))

        assert len(frames) >= 2, video

        assert len(frames) == annotation["total_frames"], video

        # Adjacent frames define the candidate motion pairs.
        n_pairs = len(frames) - 1

        if args.pairs_per_video > 0:

            indices = np.linspace(
                0, n_pairs - 1,
                min(args.pairs_per_video, n_pairs),
                dtype=int
            )

        else:
            indices = range(n_pairs)

        for index in indices:

            index = int(index)

            if (video, index) in completed:
                continue

            frame1 = read_rgb(frames[index])
            frame2 = read_rgb(frames[index + 1])

            # Decode the matching reference displacement field.
            reference = decode_reference_flow(
                flow_dir / f"flow_x_{index:05d}.jpg",
                flow_dir / f"flow_y_{index:05d}.jpg"
            )

            x1 = to_tensor(frame1, device)
            x2 = to_tensor(frame2, device)

            torch.cuda.synchronize()

            # Measure model inference separately from metric computation.
            inference_start = time.perf_counter()

            predicted = model(x1, x2)

            torch.cuda.synchronize()

            inference_time = (
                time.perf_counter() - inference_start
            )

            predicted = (
                predicted[0]
                .permute(1, 2, 0)
                .cpu()
                .numpy()
            )

            assert predicted.shape == reference.shape
            assert np.isfinite(predicted).all()

            # Use a no-motion field as a reconstruction baseline.
            zero_flow = np.zeros_like(reference)

            row = {
                "video": video,
                "pair_index": index,
                "epe": endpoint_error(
                    predicted, reference
                ),
                "outlier_rate": outlier_rate(
                    predicted, reference
                ),
                "moving_epe": moving_pixel_epe(
                    predicted, reference
                ),
                "photo_raft": photometric_error(
                    frame1, frame2, predicted
                ),
                "photo_reference": photometric_error(
                    frame1, frame2, reference
                ),
                "photo_zero": photometric_error(
                    frame1, frame2, zero_flow
                ),
                "zero_epe": endpoint_error(
                    zero_flow, reference
                ),
                "inference_ms": inference_time * 1000
            }

            rows.append(row)
            completed.add((video, index))

            # Save one representative pair for
            # each of the first eight videos.
            if video_idx < 8 and index == n_pairs // 2:

                save_visualization(
                    frame1, frame2,
                    predicted, reference,
                    visual_dir / f"video_{video_idx:02d}.jpg"
                )

            elif video_idx < 8 and index == 0:

                save_visualization(
                    frame1, frame2,
                    predicted, reference,
                    visual_dir / f"video_{video_idx:02d}_first.jpg"
                )

        # Checkpoint after every video.
        # Write intermediate results through a temporary file for safer resumption.
        temporary_path = csv_path.with_suffix(".tmp")

        pd.DataFrame(rows).to_csv(
            temporary_path, index=False
        )

        temporary_path.replace(csv_path)

        print(
            f"Video {video_idx + 1}/{len(annotations)} | "
            f"Total pairs: {len(rows)} | "
            f"Elapsed: {(time.perf_counter()-start)/60:.1f} min",
            flush=True
        )

    df = pd.DataFrame(rows)

    metrics = [
        "epe",
        "outlier_rate",
        "moving_epe",
        "photo_raft",
        "photo_reference",
        "photo_zero",
        "zero_epe",
        "inference_ms"
    ]

    # Aggregate the recorded pair-level measurements.
    summary = {
        "model": args.model,
        "gpu": torch.cuda.get_device_name(0),
        "videos": int(df["video"].nunique()),
        "frame_pairs": len(df),
        "pairs_per_video": args.pairs_per_video,
        "metrics": {
            metric: float(df[metric].mean())
            for metric in metrics
        }
    }

    with open(output_dir / "summary.json", "w") as f:

        json.dump(summary, f, indent=4)

    df.groupby("video")[metrics].mean().to_csv(
        output_dir / "per_video.csv"
    )

    print("\n===== FINAL RESULTS =====")
    print(json.dumps(summary, indent=4))
    print("\nOPTICAL FLOW EVALUATION COMPLETE!")


if __name__ == "__main__":

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--model",
        choices=["large", "small"],
        default="large"
    )

    parser.add_argument(
        "--max-videos", type=int, default=0
    )

    parser.add_argument(
        "--pairs-per-video", type=int, default=0
    )

    parser.add_argument(
        "--run-name", required=True
    )

    main(parser.parse_args())
