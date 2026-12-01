# Generate figures from saved experiment results for the project report.

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "results" / "figures"

OUT.mkdir(parents=True, exist_ok=True)

plt.rcParams.update({
    "font.size": 11,
    "figure.dpi": 150
})


# Save the current figure using the requested output name.
def save(name):

    plt.tight_layout()

    plt.savefig(
        OUT / f"{name}.png",
        dpi=300,
        bbox_inches="tight"
    )

    plt.savefig(
        OUT / f"{name}.pdf",
        bbox_inches="tight"
    )

    plt.close()

    print("Saved:", name)


# Figure 1: RGB classifier comparison

models = [
    "linear",
    "mlp",
    "statistical",
    "lstm",
    "temporal_cnn"
]

scores = []

for model in models:

    with open(ROOT / "results" / f"{model}.json") as f:
        scores.append(json.load(f)["best_macro_f1"])

plt.figure(figsize=(8, 4.5))

bars = plt.bar(
    ["Linear", "MLP", "Statistical", "LSTM", "Temporal CNN"],
    scores
)

plt.bar_label(bars, fmt="%.3f", padding=3)
plt.ylabel("Validation macro F1")
plt.ylim(0, 1.08)
plt.title("RGB Classifier Comparison")

save("01_rgb_classifiers")


# Figure 2: Optical flow photometric error

with open(
    ROOT / "results/flow_large_full/summary.json"
) as f:
    flow = json.load(f)["metrics"]

plt.figure(figsize=(7, 4.5))

bars = plt.bar(
    ["RAFT Large", "TV-L1", "Zero motion"],
    [
        flow["photo_raft"],
        flow["photo_reference"],
        flow["photo_zero"]
    ]
)

plt.bar_label(bars, fmt="%.5f", padding=3)
plt.ylabel("Normalized photometric error")
plt.ylim(0, max(flow["photo_zero"], 0.006) * 1.18)
plt.title("Optical Flow Reconstruction Error")

save("02_flow_photometric")


# Figure 3: Pose accuracy by joint

pose = pd.read_csv(
    ROOT / "results/pose_full/per_joint.csv"
)

pose = pose.sort_values("pck_20")

plt.figure(figsize=(8, 6))

plt.barh(
    pose["joint"].str.replace("_", " "),
    pose["pck_20"]
)

plt.xlabel("PCK@20 (%)")
plt.xlim(0, 105)
plt.title("Pose Agreement with AlphaPose by Joint")

save("03_pose_accuracy")


# Figure 4: Multimodal ablation

fusion = pd.read_csv(
    ROOT / "results/fusion/ablation_summary.csv"
)

fusion = fusion.sort_values("macro_f1")

plt.figure(figsize=(8, 5))

bars = plt.barh(
    fusion["model"].str.replace("_", " + ").str.upper(),
    fusion["macro_f1"]
)

plt.bar_label(bars, fmt="%.4f", padding=4)
plt.xlabel("Validation macro F1")
plt.xlim(0, 1.10)
plt.title("Multimodal Ablation Study")

save("04_multimodal_ablation")


# Figure 5: Per-class multimodal improvement

classes = pd.read_csv(
    ROOT / "results/fusion/per_class_comparison.csv"
)

labels = (
    classes["class"]
    .str.replace(r"^e\d+_", "", regex=True)
    .str.replace("_", " ")
)

x = np.arange(len(classes))

plt.figure(figsize=(12, 5))

plt.bar(
    x - 0.2,
    classes["rgb"],
    width=0.4,
    label="RGB"
)

plt.bar(
    x + 0.2,
    classes["rgb_flow_pose"],
    width=0.4,
    label="RGB + Flow + Pose"
)

plt.xticks(x, labels, rotation=45, ha="right")
plt.ylabel("Per-class F1")
plt.ylim(0, 1.08)
plt.legend()
plt.title("Per-Class Comparison of RGB and Multimodal Models")

save("05_per_class_comparison")


# Figure 6: Fusion training curves

plt.figure(figsize=(9, 5))

for model in [
    "rgb",
    "rgb_flow",
    "rgb_pose",
    "rgb_flow_pose"
]:

    with open(
        ROOT / "results/fusion" / f"{model}.json"
    ) as f:
        result = json.load(f)

    history = pd.DataFrame(result["history"])

    plt.plot(
        history["epoch"],
        history["macro_f1"],
        label=model.replace("_", " + ").upper()
    )

plt.xlabel("Epoch")
plt.ylabel("Validation macro F1")
plt.legend()
plt.title("Multimodal Classifier Learning Curves")

save("06_fusion_learning_curves")

print("\nALL FIGURES COMPLETE!")
