# Summarize completed fusion runs and compare their validation performance.

import json
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]

result_dir = ROOT / "results" / "fusion"

models = [
    "rgb",
    "flow",
    "pose",
    "rgb_flow",
    "rgb_pose",
    "flow_pose",
    "rgb_flow_pose"
]

rows = []

for model in models:

    path = result_dir / f"{model}.json"

    # Skip experiments whose result files have not been produced.
    if not path.exists():
        print("Pending:", model)
        continue

    with open(path) as f:
        result = json.load(f)

    rows.append({
        "model": model,
        "input_dim": result["input_dim"],
        "parameters": result["parameters"],
        "best_epoch": result["best_epoch"],
        "macro_f1": result["best_macro_f1"],
        "runtime_seconds": result["runtime_seconds"]
    })

if not rows:
    raise RuntimeError("No completed experiments.")

df = pd.DataFrame(rows)

if "rgb" in df["model"].values:

    # Use the RGB-only experiment as the comparison baseline.
    baseline = df.loc[
        df["model"] == "rgb", "macro_f1"
    ].iloc[0]

    df["delta_vs_rgb"] = (
        df["macro_f1"] - baseline
    )

df = df.sort_values(
    "macro_f1", ascending=False
)

print("\n===== MULTIMODAL ABLATION RESULTS =====")

print(df.to_string(
    index=False,
    float_format=lambda x: f"{x:.4f}"
))

df.to_csv(
    result_dir / "ablation_summary.csv",
    index=False
)

print("\nSaved ablation_summary.csv")
