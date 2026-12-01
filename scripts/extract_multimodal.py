# Extract aligned optical flow and pose descriptors for each sampled video frame.

import argparse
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

from cpr_data import data_file, video_file
from src.optical_flow import OpticalFlowEstimator
from src.pose import PoseEstimator

from src.multimodal_features import (
    flow_features,
    pose_features
)


NUM_FRAMES = 32
STRIDE = 4
WIDTH = 320
HEIGHT = 192


# Read adjacent frame pairs at the same sampling positions used for RGB.
def load_sampled_pairs(path):

    cap = cv2.VideoCapture(str(path))

    frames = {}

    index = 0

    # Last required pair is (124, 125).
    max_index = (NUM_FRAMES - 1) * STRIDE + 1

    while index <= max_index:

        success, frame = cap.read()

        if not success:
            break

        # Retain each sampled frame and its immediate successor.
        if index % STRIDE in [0, 1]:

            frame = cv2.resize(
                frame,
                (WIDTH, HEIGHT),
                interpolation=cv2.INTER_AREA
            )

            frame = cv2.cvtColor(
                frame, cv2.COLOR_BGR2RGB
            )

            frames[index] = frame

        index += 1

    cap.release()

    if not frames:
        raise IOError(f"No frames read: {path}")

    first_frames = []
    second_frames = []

    last_sample = frames[0]

    for i in range(NUM_FRAMES):

        k = i * STRIDE

        # Repeat available frames when a clip ends before the requested sample.
        first = frames.get(k, last_sample)
        second = frames.get(k + 1, first)

        first_frames.append(first)
        second_frames.append(second)

        last_sample = first

    x1 = torch.from_numpy(
        np.stack(first_frames)
    ).permute(0, 3, 1, 2)

    x2 = torch.from_numpy(
        np.stack(second_frames)
    ).permute(0, 3, 1, 2)

    return x1, x2


# Run both pretrained estimators in batches and collect their descriptors.
@torch.inference_mode()
def extract_video(
    path, flow_model, pose_model,
    device, batch_size
):

    x1, x2 = load_sampled_pairs(path)

    flow_parts = []
    pose_parts = []

    for start in range(0, NUM_FRAMES, batch_size):

        a = x1[start:start + batch_size].to(device)
        b = x2[start:start + batch_size].to(device)

        # Estimate motion between the two adjacent frames.
        flow = flow_model(a, b)

        flow_parts.append(
            flow_features(flow).cpu()
        )

        # Estimate body pose at the first frame of each pair.
        predictions = pose_model(a)

        pose_parts.append(
            torch.stack([
                pose_features(p, HEIGHT, WIDTH)
                for p in predictions
            ]).cpu()
        )

    flow = torch.cat(flow_parts, dim=0)
    pose = torch.cat(pose_parts, dim=0)

    assert flow.shape == (32, 96)
    assert pose.shape == (32, 77)

    assert torch.isfinite(flow).all()
    assert torch.isfinite(pose).all()

    return flow, pose


# Replace the destination only after writing the temporary checkpoint.
def atomic_save(data, path):

    temporary = path.with_suffix(".tmp")

    torch.save(data, temporary)

    temporary.replace(path)


def main(args):

    assert torch.cuda.is_available()

    device = torch.device("cuda")

    print("GPU:", torch.cuda.get_device_name(0))
    print("Split:", args.split)

    if args.split == "test":

        df = pd.read_csv(
            data_file("sample_submission.csv"),
            dtype={"video_id": str}
        )

        video_split = "test"

    else:

        df = pd.read_csv(
            ROOT / "data" / f"{args.split}_split.csv",
            dtype={"video_id": str}
        )

        video_split = "train"

    if args.limit > 0:
        df = df.iloc[:args.limit].copy()

    ids = df["video_id"].tolist()

    error_cols = [
        col for col in df.columns
        if col.startswith("e")
        and col[1:3].isdigit()
    ]

    output_dir = ROOT / "features"
    output_dir.mkdir(exist_ok=True)

    suffix = "_pilot" if args.limit > 0 else ""

    prefix = f"{args.split}{suffix}"

    progress_path = (
        output_dir / f"{prefix}_multimodal_progress.pt"
    )

    flow_path = (
        output_dir / f"{prefix}_flow_features.pt"
    )

    pose_path = (
        output_dir / f"{prefix}_pose_features.pt"
    )

    flows = []
    poses = []
    completed_ids = []

    # Recover cached descriptors and identifiers from an interrupted extraction.
    if progress_path.exists():

        saved = torch.load(
            progress_path, map_location="cpu"
        )

        flows = list(saved["flow"].unbind(0))
        poses = list(saved["pose"].unbind(0))
        completed_ids = saved["video_ids"]

        assert completed_ids == ids[:len(completed_ids)]

        print("Resuming at:", len(completed_ids))

    elif flow_path.exists() and pose_path.exists():

        flow_saved = torch.load(
            flow_path, map_location="cpu"
        )

        pose_saved = torch.load(
            pose_path, map_location="cpu"
        )

        assert flow_saved["video_ids"] == ids
        assert pose_saved["video_ids"] == ids

        assert flow_saved["features"].shape == (
            len(ids), 32, 96
        )

        assert pose_saved["features"].shape == (
            len(ids), 32, 77
        )

        print("Features already complete.")
        return

    print("Loading RAFT Large...")

    flow_model = OpticalFlowEstimator(
        model_name="large"
    ).to(device).eval()

    print("Loading Keypoint R-CNN...")

    pose_model = PoseEstimator(
        min_size=HEIGHT,
        max_size=WIDTH
    ).to(device).eval()

    start = time.perf_counter()
    initial_count = len(completed_ids)

    # Continue from the first video not yet processed.
    for i in range(initial_count, len(df)):

        video_id = ids[i]

        path = video_file(
            video_id, video_split
        )

        flow, pose = extract_video(
            path,
            flow_model,
            pose_model,
            device,
            args.batch_size
        )

        flows.append(flow)
        poses.append(pose)
        completed_ids.append(video_id)

        if (i + 1) % 25 == 0 or i + 1 == len(df):

            atomic_save({
                "flow": torch.stack(flows),
                "pose": torch.stack(poses),
                "video_ids": completed_ids
            }, progress_path)

            elapsed = time.perf_counter() - start

            processed = i + 1 - initial_count

            rate = processed / max(elapsed, 1e-6)

            remaining = (
                len(df) - i - 1
            ) / max(rate, 1e-6)

            print(
                f"{i + 1}/{len(df)} videos | "
                f"{rate:.2f} videos/sec | "
                f"ETA: {remaining/60:.1f} min",
                flush=True
            )

    assert completed_ids == ids

    flow_tensor = torch.stack(flows)
    pose_tensor = torch.stack(poses)

    assert flow_tensor.shape == (len(df), 32, 96)
    assert pose_tensor.shape == (len(df), 32, 77)

    flow_data = {
        "features": flow_tensor,
        "video_ids": completed_ids
    }

    pose_data = {
        "features": pose_tensor,
        "video_ids": completed_ids
    }

    if args.split != "test":

        assert len(error_cols) == 13

        labels = torch.tensor(
            df[error_cols].to_numpy(dtype=np.float32)
        )

        flow_data["labels"] = labels
        pose_data["labels"] = labels

    atomic_save(flow_data, flow_path)
    atomic_save(pose_data, pose_path)

    progress_path.unlink(missing_ok=True)

    print("Flow shape:", flow_tensor.shape)
    print("Pose shape:", pose_tensor.shape)

    print(
        "Pose detection rate:",
        pose_tensor[:, :, -1].mean().item() * 100
    )

    print("Saved:", flow_path)
    print("Saved:", pose_path)

    print("MULTIMODAL EXTRACTION COMPLETE!")


if __name__ == "__main__":

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--split",
        choices=["train", "val", "test"],
        required=True
    )

    parser.add_argument(
        "--batch-size", type=int, default=4
    )

    parser.add_argument(
        "--limit", type=int, default=0
    )

    main(parser.parse_args())
