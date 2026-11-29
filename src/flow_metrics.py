import cv2
import numpy as np


def decode_reference_flow(x_path, y_path):

    x = cv2.imread(str(x_path), cv2.IMREAD_GRAYSCALE)
    y = cv2.imread(str(y_path), cv2.IMREAD_GRAYSCALE)

    if x is None or y is None:
        raise IOError("Could not read reference flow")

    x = (x.astype(np.float32) - 127.5) / 127.5 * 20
    y = (y.astype(np.float32) - 127.5) / 127.5 * 20

    return np.stack([x, y], axis=-1)


def endpoint_error(predicted, reference):

    assert predicted.shape == reference.shape

    predicted = np.clip(predicted, -20, 20)

    error = np.linalg.norm(
        predicted - reference, axis=-1
    )

    return float(error.mean())


def outlier_rate(predicted, reference, threshold=3.0):

    assert predicted.shape == reference.shape

    predicted = np.clip(predicted, -20, 20)

    error = np.linalg.norm(
        predicted - reference, axis=-1
    )

    return float(100 * (error > threshold).mean())


def moving_pixel_epe(predicted, reference, threshold=1.0):

    predicted = np.clip(predicted, -20, 20)

    magnitude = np.linalg.norm(reference, axis=-1)
    mask = magnitude >= threshold

    if not mask.any():
        return float("nan")

    error = np.linalg.norm(
        predicted - reference, axis=-1
    )

    return float(error[mask].mean())


def warp_frame(frame, flow):

    h, w = flow.shape[:2]

    grid_x, grid_y = np.meshgrid(
        np.arange(w, dtype=np.float32),
        np.arange(h, dtype=np.float32)
    )

    map_x = grid_x + flow[:, :, 0]
    map_y = grid_y + flow[:, :, 1]

    warped = cv2.remap(
        frame.astype(np.float32),
        map_x.astype(np.float32),
        map_y.astype(np.float32),
        interpolation=cv2.INTER_LINEAR,
        borderMode=cv2.BORDER_REPLICATE
    )

    return warped


def photometric_error(frame1, frame2, flow):

    warped = warp_frame(frame2, flow)

    difference = np.abs(
        frame1.astype(np.float32) - warped
    )

    return float(difference.mean() / 255.0)
