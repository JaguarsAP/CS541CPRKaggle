# Wrap pretrained Keypoint R-CNN to extract a single COCO-format person pose per frame.

import torch
import torch.nn as nn

from torchvision.models.detection import (
    keypointrcnn_resnet50_fpn,
    KeypointRCNN_ResNet50_FPN_Weights
)


# Maintain the standard ordering of the 17 COCO joints.
COCO_KEYPOINT_NAMES = [
    "nose",
    "left_eye",
    "right_eye",
    "left_ear",
    "right_ear",
    "left_shoulder",
    "right_shoulder",
    "left_elbow",
    "right_elbow",
    "left_wrist",
    "right_wrist",
    "left_hip",
    "right_hip",
    "left_knee",
    "right_knee",
    "left_ankle",
    "right_ankle"
]


class PoseEstimator(nn.Module):

    def __init__(
        self,
        score_threshold=0.5,
        min_size=540,
        max_size=960
    ):

        super().__init__()

        weights = KeypointRCNN_ResNet50_FPN_Weights.DEFAULT

        self.model = keypointrcnn_resnet50_fpn(
            weights=weights,
            min_size=min_size,
            max_size=max_size
        )

        self.transforms = weights.transforms()
        self.score_threshold = score_threshold

        self.model.eval()

        for parameter in self.model.parameters():
            parameter.requires_grad = False

    @torch.inference_mode()
    def forward(self, frames):
        """
        Input:
            frames: [B, 3, H, W], RGB uint8

        Output:
            List of dictionaries, one per frame.
        """

        assert frames.ndim == 4
        assert frames.dtype == torch.uint8

        images = [
            self.transforms(frame)
            for frame in frames
        ]

        # Run the detector on the list of individual images.
        predictions = self.model(images)

        results = []

        for prediction in predictions:

            # Filter detections using the configured person and confidence criteria.
            keep = (
                (prediction["scores"] >= self.score_threshold)
                & (prediction["labels"] == 1)
            )

            indices = torch.where(keep)[0]

            # Represent missing detections explicitly for downstream feature extraction.
            if len(indices) == 0:

                results.append({
                    "detected": False,
                    "keypoints": torch.zeros(
                        17, 2, device=frames.device
                    ),
                    "keypoint_scores": torch.zeros(
                        17, device=frames.device
                    ),
                    "score": 0.0,
                    "box": None
                })

                continue

            # Select the highest-confidence person.
            # Choose the highest-scoring retained detection.
            best = indices[
                prediction["scores"][indices].argmax()
            ]

            results.append({
                "detected": True,
                "keypoints":
                    prediction["keypoints"][best, :, :2],
                "keypoint_scores":
                    prediction["keypoints_scores"][best],
                "score":
                    prediction["scores"][best].item(),
                "box":
                    prediction["boxes"][best]
            })

        return results
