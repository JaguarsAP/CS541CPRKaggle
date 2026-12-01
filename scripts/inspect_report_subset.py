# Inspect the report subset and its available reference annotations.

from pathlib import Path
import pickle

import numpy as np
import cv2

ROOT = Path(
    "/projectnb/cs541/materials/"
    "cpr_challenge/flow_pose_subset"
)

print("===== OPTICAL FLOW SUBSET =====")

flow_dirs = sorted({
    p.parent
    for p in ROOT.rglob("flow_x_*.jpg")
})

print("Flow directories:", len(flow_dirs))

for flow_dir in flow_dirs[:3]:

    camera = flow_dir.name.removeprefix("of")
    rgb_dir = flow_dir.parent / camera

    rgb_files = sorted(rgb_dir.glob("*.jpg"))
    x_files = sorted(flow_dir.glob("flow_x_*.jpg"))
    y_files = sorted(flow_dir.glob("flow_y_*.jpg"))

    print("\nRGB directory:", rgb_dir.relative_to(ROOT))
    print("Flow directory:", flow_dir.relative_to(ROOT))

    print("RGB frames:", len(rgb_files))
    print("Horizontal flow files:", len(x_files))
    print("Vertical flow files:", len(y_files))

    print("First RGB filenames:")
    print([p.name for p in rgb_files[:5]])

    print("First flow X filenames:")
    print([p.name for p in x_files[:5]])

    print("First flow Y filenames:")
    print([p.name for p in y_files[:5]])

    if rgb_files:
        image = cv2.imread(str(rgb_files[0]))
        print("RGB shape:", image.shape)

    if x_files:
        flow = cv2.imread(
            str(x_files[0]),
            cv2.IMREAD_GRAYSCALE
        )

        print("Flow shape:", flow.shape)
        print("Flow pixel range:", flow.min(), flow.max())


print("\n===== POSE SUBSET =====")

# Instructor-provided local reference file.
with open(ROOT / "keypoints.pkl", "rb") as f:
    annotations = pickle.load(f)

print("Annotation type:", type(annotations))
print("Number of annotations:", len(annotations))

example = annotations[0]

print("Annotation keys:", list(example.keys()))

for key, value in example.items():

    if isinstance(value, np.ndarray):

        print(
            key,
            "shape:", value.shape,
            "dtype:", value.dtype,
            "min:", value.min(),
            "max:", value.max()
        )

    else:
        print(key, ":", value)

print("\nFirst five annotated videos:")

for annotation in annotations[:5]:

    print(
        annotation["frame_dir"],
        "frames:", annotation["total_frames"]
    )

print("\nSUBSET INSPECTION COMPLETE!")
