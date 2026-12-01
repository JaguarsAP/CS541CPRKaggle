# Generate camera-view-specific training and validation CSVs.

from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]

train = pd.read_csv(ROOT / "data/train_split.csv")
val = pd.read_csv(ROOT / "data/val_split.csv")

assert set(train["take"]).isdisjoint(val["take"])

full = pd.concat([train, val], ignore_index=True)

print("Total videos:", len(full))

print("\nCamera distribution:")
print(full["view"].value_counts())

print("\nClass distribution by camera:")
print(pd.crosstab(full["class_name"], full["view"]))

output_dir = ROOT / "data/view_splits"
output_dir.mkdir(exist_ok=True)

# Create one experiment split per camera view.
for view in sorted(full["view"].unique()):

    # Exclude the selected view from training and retain that view for validation.
    train_split = train[train["view"] != view].copy()
    val_split = val[val["view"] == view].copy()

    assert set(train_split["take"]).isdisjoint(
        val_split["take"]
    )

    assert view not in train_split["view"].unique()

    train_split.to_csv(
        output_dir / f"train_holdout_{view}.csv",
        index=False
    )

    val_split.to_csv(
        output_dir / f"val_holdout_{view}.csv",
        index=False
    )

    print(f"\n===== HOLDOUT {view} =====")
    print("Training videos:", len(train_split))
    print("Validation videos:", len(val_split))
    print("Training views:", train_split["view"].unique())
    print("Validation views:", val_split["view"].unique())
    print("Training classes:", train_split["class_id"].nunique())
    print("Validation classes:", val_split["class_id"].nunique())

print("\nALL VIEW SPLITS COMPLETE!")
