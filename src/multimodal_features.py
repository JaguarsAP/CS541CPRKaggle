# Convert dense optical flow and pose detections into compact frame-level descriptors.

import torch
import torch.nn.functional as F


def flow_features(flow):
    """
    Input:  [B, 2, H, W]
    Output: [B, 96]

    Compute six motion statistics in each
    cell of a 4x4 spatial grid.
    """

    dx = flow[:, 0:1]
    dy = flow[:, 1:2]

    magnitude = torch.sqrt(dx**2 + dy**2)

    features = []

    # Summarize horizontal motion, vertical motion and speed in spatial regions.
    for component in [dx, dy, magnitude]:

        mean = F.adaptive_avg_pool2d(
            component, (4, 4)
        )

        mean_squared = F.adaptive_avg_pool2d(
            component**2, (4, 4)
        )

        # Compute regional standard deviation from the first and second moments.
        std = torch.sqrt(
            (mean_squared - mean**2).clamp(min=0)
        )

        features.extend([mean, std])

    return torch.cat(features, dim=1).flatten(1)


def joint_angle(a, b, c):
    """
    Angle ABC, normalized to [0, 1].
    """

    # Form vectors from the middle joint to its two neighbors.
    u = a - b
    v = c - b

    cosine = (
        torch.dot(u, v)
        / (u.norm() * v.norm()).clamp(min=1e-6)
    )

    return torch.acos(
        cosine.clamp(-1, 1)
    ) / torch.pi


def pose_features(prediction, height, width):
    """
    Output: [77]

    34 absolute normalized coordinates
    34 body-relative coordinates
    8 joint angles
    1 detection indicator
    """

    points = prediction["keypoints"]

    # Use a fallback descriptor when no person is detected.
    if not prediction["detected"]:

        return torch.zeros(
            77, device=points.device
        )

    scale = points.new_tensor([width, height])

    # Normalize absolute joint coordinates by image dimensions.
    absolute = points / scale

    # Center the skeleton at the midpoint
    # between the two shoulders.
    center = (points[5] + points[6]) / 2

    shoulder_width = (
        points[5] - points[6]
    ).norm()

    hip_center = (
        points[11] + points[12]
    ) / 2

    torso_length = (
        center - hip_center
    ).norm()

    # Use body geometry to scale the centered skeleton.
    body_scale = torch.maximum(
        shoulder_width, torso_length
    ).clamp(min=1.0)

    relative = (
        (points - center) / body_scale
    ).clamp(-5, 5)

    # Select joint triplets for angle-based posture features.
    angle_indices = [
        (5, 7, 9),     # Left elbow
        (6, 8, 10),    # Right elbow
        (7, 5, 11),    # Left shoulder
        (8, 6, 12),    # Right shoulder
        (5, 11, 13),   # Left hip
        (6, 12, 14),   # Right hip
        (11, 13, 15),  # Left knee
        (12, 14, 16)   # Right knee
    ]

    angles = torch.stack([
        joint_angle(points[a], points[b], points[c])
        for a, b, c in angle_indices
    ])

    return torch.cat([
        absolute.flatten(),
        relative.flatten(),
        angles,
        points.new_tensor([1.0])
    ])
