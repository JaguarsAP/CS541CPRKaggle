# Compare per-class F1 scores across fusion experiments.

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

combined = None

# Read each experiment’s class-level scores into a common comparison table.
for model in models:

    df = pd.read_csv(
        result_dir / f"{model}_per_class.csv"
    )

    df = df.rename(columns={"f1": model})

    if combined is None:
        combined = df
    else:
        # Align results by class rather than relying on row positions.
        combined = combined.merge(
            df,
            on="class",
            validate="one_to_one"
        )

for model in [
    "rgb_flow",
    "rgb_pose",
    "rgb_flow_pose"
]:

    combined[f"{model}_delta"] = (
        combined[model] - combined["rgb"]
    )

print("\n===== PER-CLASS F1 =====")

print(combined.to_string(
    index=False,
    float_format=lambda x: f"{x:.4f}"
))

combined.to_csv(
    result_dir / "per_class_comparison.csv",
    index=False
)

print("\n===== LARGEST MULTIMODAL IMPROVEMENTS =====")

print(
    combined[
        ["class", "rgb", "rgb_flow_pose",
         "rgb_flow_pose_delta"]
    ]
    .sort_values(
        "rgb_flow_pose_delta",
        ascending=False
    )
    .to_string(index=False)
)

print("\nANALYSIS COMPLETE!")
