# Compare predicted joints against valid reference keypoints.

import numpy as np


def valid_reference_mask(
    reference,
    reference_scores,
    confidence_threshold=0.3,
    width=960,
    height=540
):

    reference = np.asarray(reference)
    reference_scores = np.asarray(reference_scores)

    # Exclude reference joints that fail the validity criteria.
    valid = (
        np.isfinite(reference).all(axis=1)
        & np.isfinite(reference_scores)
        & (reference_scores >= confidence_threshold)
        & (reference[:, 0] >= 0)
        & (reference[:, 0] < width)
        & (reference[:, 1] >= 0)
        & (reference[:, 1] < height)
    )

    return valid


# Calculate Euclidean pixel distances between corresponding joints.
def keypoint_distances(predicted, reference):

    predicted = np.asarray(predicted)
    reference = np.asarray(reference)

    assert predicted.shape == (17, 2)
    assert reference.shape == (17, 2)

    return np.linalg.norm(
        predicted - reference,
        axis=1
    )


def evaluate_keypoints(
    predicted,
    reference,
    reference_scores,
    detected=True,
    confidence_threshold=0.3
):

    valid = valid_reference_mask(
        reference,
        reference_scores,
        confidence_threshold
    )

    # Initialize unmatched joints as missing rather than assigning zero error.
    distances = np.full(17, np.nan)

    if detected:

        distances[valid] = keypoint_distances(
            predicted,
            reference
        )[valid]

    return {
        "distances": distances,
        "valid": valid,
        "valid_count": int(valid.sum()),
        "detected": detected,
        "error_sum": float(np.nansum(distances)),
        "matched_count": int(
            np.isfinite(distances).sum()
        ),
        "correct_10": int(
            (distances <= 10).sum()
        ),
        "correct_20": int(
            (distances <= 20).sum()
        ),
        "correct_50": int(
            (distances <= 50).sum()
        )
    }
