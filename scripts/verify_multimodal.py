# Validate cached modality shapes, labels and identifiers before fusion training.

import sys
from pathlib import Path

import pandas as pd
import torch

ROOT = Path(__file__).resolve().parents[1]

sys.path.insert(0, str(ROOT / "starter"))

from cpr_data import data_file

sample = pd.read_csv(
    data_file("sample_submission.csv"),
    dtype={"video_id": str}
)

error_cols = sample.columns[1:].tolist()

# Check all dataset partitions independently.
for split in ["train", "val", "test"]:

    print(f"\n===== {split.upper()} =====")

    if split == "test":
        df = sample
    else:
        df = pd.read_csv(
            ROOT / "data" / f"{split}_split.csv",
            dtype={"video_id": str}
        )

    ids = df["video_id"].tolist()

    assert len(ids) == len(set(ids))

    paths = {
        "rgb": f"{split}_features.pt",
        "flow": f"{split}_flow_features.pt",
        "pose": f"{split}_pose_features.pt"
    }

    # Specify expected feature widths for each modality.
    dimensions = {
        "rgb": 512,
        "flow": 96,
        "pose": 77
    }

    for modality, filename in paths.items():

        data = torch.load(
            ROOT / "features" / filename,
            map_location="cpu"
        )

        x = data["features"]

        assert x.shape == (
            len(df), 32, dimensions[modality]
        )

        assert torch.isfinite(x).all()

        # Check identifier alignment when the cache includes video IDs.
        if "video_ids" in data:
            assert data["video_ids"] == ids
        else:
            assert modality == "rgb"
            assert split != "test"

            print(
                "RGB IDs not stored; checking labels "
                "and original CSV ordering."
            )

        # Compare cached targets with the labeled split CSV.
        if split != "test":

            expected = torch.tensor(
                df[error_cols].to_numpy(),
                dtype=torch.float32
            )

            assert torch.equal(
                data["labels"].float(),
                expected
            )

        print(
            f"{modality}: {tuple(x.shape)} | "
            f"Mean: {x.mean():.4f} | "
            f"Std: {x.std():.4f} | PASSED"
        )

        if modality == "pose":

            print(
                "Detection rate:",
                100 * x[:, :, -1].mean().item()
            )

print("\nALL FEATURE INTEGRITY CHECKS PASSED!")
