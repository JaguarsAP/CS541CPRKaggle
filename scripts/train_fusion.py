# Train temporal CNNs on different combinations of RGB, flow and pose features.

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn

from sklearn.metrics import f1_score
from torch.utils.data import DataLoader, TensorDataset

ROOT = Path(__file__).resolve().parents[1]

sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "starter"))

from src.fusion import FusionTemporalCNN
from cpr_data import data_file, check_submission


# Define modality combinations for the ablation experiments.
EXPERIMENTS = {
    "rgb": ["rgb"],
    "flow": ["flow"],
    "pose": ["pose"],
    "rgb_flow": ["rgb", "flow"],
    "rgb_pose": ["rgb", "pose"],
    "flow_pose": ["flow", "pose"],
    "rgb_flow_pose": ["rgb", "flow", "pose"]
}


# Resolve the cached feature file for a split and modality.
def load_features(split, modality):

    if modality == "rgb":
        filename = f"{split}_features.pt"
    else:
        filename = f"{split}_{modality}_features.pt"

    return torch.load(
        ROOT / "features" / filename,
        map_location="cpu"
    )


def prepare_features(modalities):

    train_parts = []
    val_parts = []
    test_parts = []

    statistics = {}

    for modality in modalities:

        train = load_features("train", modality)
        val = load_features("val", modality)
        test = load_features("test", modality)

        x_train = train["features"].float()
        x_val = val["features"].float()
        x_test = test["features"].float()

        # Calculate normalization using training only.
        # Estimate normalization statistics from training features only.
        mean = x_train.mean(
            dim=(0, 1), keepdim=True
        )

        std = x_train.std(
            dim=(0, 1),
            keepdim=True,
            unbiased=False
        ).clamp(min=1e-4)

        train_parts.append(
            (x_train - mean) / std
        )

        val_parts.append(
            (x_val - mean) / std
        )

        test_parts.append(
            (x_test - mean) / std
        )

        statistics[modality] = {
            "mean": mean,
            "std": std
        }

    # Concatenate modalities along the feature axis, retaining frame order.
    train_x = torch.cat(train_parts, dim=-1)
    val_x = torch.cat(val_parts, dim=-1)
    test_x = torch.cat(test_parts, dim=-1)

    train_y = load_features(
        "train", "rgb"
    )["labels"].float()

    val_y = load_features(
        "val", "rgb"
    )["labels"].float()

    for x in [train_x, val_x, test_x]:
        assert torch.isfinite(x).all()

    return (
        train_x, train_y,
        val_x, val_y,
        test_x, statistics
    )


# Return independent class probabilities in input order.
@torch.inference_mode()
def predict(model, features, device):

    model.eval()

    loader = DataLoader(
        features,
        batch_size=128,
        shuffle=False
    )

    probabilities = []

    for x in loader:

        logits = model(x.to(device))

        probabilities.append(
            torch.sigmoid(logits).cpu()
        )

    return torch.cat(probabilities).numpy()


def main(args):

    start = time.perf_counter()

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)

    device = torch.device(
        "cuda" if torch.cuda.is_available()
        else "cpu"
    )

    modalities = EXPERIMENTS[args.model]

    print("\n===== EXPERIMENT:", args.model, "=====")
    print("Modalities:", modalities)
    print("Device:", device)

    (
        train_x, train_y,
        val_x, val_y,
        test_x, statistics
    ) = prepare_features(modalities)

    print("Train shape:", train_x.shape)
    print("Val shape:", val_x.shape)
    print("Test shape:", test_x.shape)

    train_loader = DataLoader(
        TensorDataset(train_x, train_y),
        batch_size=args.batch_size,
        shuffle=True
    )

    val_loader = DataLoader(
        TensorDataset(val_x, val_y),
        batch_size=args.batch_size,
        shuffle=False
    )

    model = FusionTemporalCNN(
        input_dim=train_x.shape[-1]
    ).to(device)

    # Compute class-specific weights to account for label imbalance.
    positives = train_y.sum(dim=0)
    negatives = len(train_y) - positives

    pos_weight = (
        negatives / positives.clamp(min=1)
    ).to(device)

    criterion = nn.BCEWithLogitsLoss(
        pos_weight=pos_weight
    )

    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=args.lr,
        weight_decay=1e-4
    )

    checkpoint_dir = ROOT / "checkpoints" / "fusion"
    result_dir = ROOT / "results" / "fusion"
    submission_dir = ROOT / "submissions" / "fusion"

    for directory in [
        checkpoint_dir,
        result_dir,
        submission_dir
    ]:
        directory.mkdir(
            parents=True, exist_ok=True
        )

    checkpoint_path = (
        checkpoint_dir / f"{args.model}.pt"
    )

    best_f1 = -1.0
    best_epoch = 0
    stale_epochs = 0

    history = []

    # Alternate optimization on training batches and validation evaluation.
    for epoch in range(1, args.epochs + 1):

        model.train()
        train_loss = 0.0

        for x, y in train_loader:

            x = x.to(device)
            y = y.to(device)

            optimizer.zero_grad()

            logits = model(x)

            loss = criterion(logits, y)

            loss.backward()
            optimizer.step()

            train_loss += (
                loss.item() * len(x)
            )

        train_loss /= len(train_x)

        model.eval()

        val_loss = 0.0
        probabilities = []

        with torch.inference_mode():

            for x, y in val_loader:

                x = x.to(device)
                y = y.to(device)

                logits = model(x)

                loss = criterion(logits, y)

                val_loss += (
                    loss.item() * len(x)
                )

                probabilities.append(
                    torch.sigmoid(logits).cpu()
                )

        val_loss /= len(val_x)

        probabilities = torch.cat(
            probabilities
        ).numpy()

        predictions = (
            probabilities >= 0.5
        ).astype(np.int32)

        # Select models using equally weighted class-level F1 scores.
        macro_f1 = f1_score(
            val_y.numpy(),
            predictions,
            average="macro",
            zero_division=0
        )

        history.append({
            "epoch": epoch,
            "train_loss": train_loss,
            "val_loss": val_loss,
            "macro_f1": float(macro_f1)
        })

        print(
            f"Epoch {epoch:03d} | "
            f"Train loss: {train_loss:.4f} | "
            f"Val loss: {val_loss:.4f} | "
            f"F1: {macro_f1:.4f}",
            flush=True
        )

        # Save the best validation checkpoint and its normalization statistics.
        if macro_f1 > best_f1:

            best_f1 = float(macro_f1)
            best_epoch = epoch
            stale_epochs = 0

            torch.save({
                "model_name": args.model,
                "modalities": modalities,
                "input_dim": train_x.shape[-1],
                "model_state_dict": model.state_dict(),
                "statistics": statistics,
                "epoch": epoch,
                "macro_f1": best_f1
            }, checkpoint_path)

        else:
            stale_epochs += 1

        # Stop after the configured patience without improvement.
        if stale_epochs >= args.patience:

            print("Early stopping.")
            break

    # Restore best validation checkpoint.
    checkpoint = torch.load(
        checkpoint_path,
        map_location=device
    )

    model.load_state_dict(
        checkpoint["model_state_dict"]
    )

    val_probs = predict(model, val_x, device)
    test_probs = predict(model, test_x, device)

    np.savez_compressed(
        result_dir / f"{args.model}_predictions.npz",
        val_probabilities=val_probs,
        val_labels=val_y.numpy(),
        test_probabilities=test_probs
    )

    sample = pd.read_csv(
        data_file("sample_submission.csv"),
        dtype={"video_id": str}
    )

    test_ids = load_features(
        "test", "rgb"
    )["video_ids"]

    # Verify prediction order matches the Kaggle submission template.
    assert test_ids == sample["video_id"].tolist()

    assert test_probs.shape == (len(sample), 13)

    per_class_f1 = f1_score(
        val_y.numpy(),
        (val_probs >= 0.5).astype(np.int32),
        average=None,
        zero_division=0
    )

    pd.DataFrame({
        "class": sample.columns[1:],
        "f1": per_class_f1
    }).to_csv(
        result_dir / f"{args.model}_per_class.csv",
        index=False
    )

    threshold_results = []

    # Export candidate submissions at several probability cutoffs.
    for threshold in [
        0.50, 0.35, 0.25, 0.15, 0.10, 0.05
    ]:

        predictions = (
            test_probs >= threshold
        ).astype(np.int32)

        submission = sample.copy()

        submission.iloc[:, 1:] = predictions

        check_submission(submission, sample)

        submission.to_csv(
            submission_dir /
            f"{args.model}_{threshold:.2f}.csv",
            index=False
        )

        counts = predictions.sum(axis=1)

        threshold_results.append({
            "threshold": threshold,
            "mean_errors": float(counts.mean()),
            "zero_error": int((counts == 0).sum()),
            "single_error": int((counts == 1).sum()),
            "multi_error": int((counts > 1).sum())
        })

    summary = {
        "model": args.model,
        "modalities": modalities,
        "input_dim": train_x.shape[-1],
        "parameters": sum(
            p.numel() for p in model.parameters()
        ),
        "best_epoch": best_epoch,
        "best_macro_f1": best_f1,
        "runtime_seconds": time.perf_counter() - start,
        "config": vars(args),
        "threshold_results": threshold_results,
        "history": history
    }

    with open(
        result_dir / f"{args.model}.json", "w"
    ) as f:
        json.dump(summary, f, indent=4)

    print("\n===== FINAL RESULT =====")
    print("Model:", args.model)
    print("Best epoch:", best_epoch)
    print("Best validation F1:", best_f1)
    print("FUSION EXPERIMENT COMPLETE!")


if __name__ == "__main__":

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--model",
        choices=list(EXPERIMENTS),
        required=True
    )

    parser.add_argument(
        "--epochs", type=int, default=100
    )

    parser.add_argument(
        "--batch-size", type=int, default=32
    )

    parser.add_argument(
        "--lr", type=float, default=0.001
    )

    parser.add_argument(
        "--patience", type=int, default=15
    )

    parser.add_argument(
        "--seed", type=int, default=42
    )

    main(parser.parse_args())
