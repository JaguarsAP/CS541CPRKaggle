# Wrap pretrained RAFT models for inference on consecutive RGB frames.

import torch
import torch.nn as nn
import torch.nn.functional as F

from torchvision.models.optical_flow import (
    raft_large,
    raft_small,
    Raft_Large_Weights,
    Raft_Small_Weights
)


class OpticalFlowEstimator(nn.Module):

    def __init__(self, model_name="large"):
        super().__init__()

        # Select the requested pretrained RAFT variant.
        if model_name == "large":

            weights = Raft_Large_Weights.DEFAULT
            self.model = raft_large(weights=weights)

        elif model_name == "small":

            weights = Raft_Small_Weights.DEFAULT
            self.model = raft_small(weights=weights)

        else:
            raise ValueError(
                f"Unknown RAFT model: {model_name}"
            )

        self.transforms = weights.transforms()

        self.model.eval()

        for parameter in self.model.parameters():
            parameter.requires_grad = False

    @torch.inference_mode()
    def forward(self, frame1, frame2, updates=12):
        """
        Inputs:
            frame1: [B, 3, H, W], RGB uint8
            frame2: [B, 3, H, W], RGB uint8

        Output:
            flow: [B, 2, H, W], pixel displacement
        """

        assert frame1.shape == frame2.shape
        assert frame1.dtype == torch.uint8
        assert frame2.dtype == torch.uint8

        h, w = frame1.shape[-2:]

        # RAFT requires dimensions divisible by 8.
        # Pad spatial dimensions to multiples of eight for RAFT.
        pad_h = (-h) % 8
        pad_w = (-w) % 8

        frame1, frame2 = self.transforms(
            frame1, frame2
        )

        frame1 = F.pad(
            frame1,
            (0, pad_w, 0, pad_h),
            mode="replicate"
        )

        frame2 = F.pad(
            frame2,
            (0, pad_w, 0, pad_h),
            mode="replicate"
        )

        predictions = self.model(
            frame1,
            frame2,
            num_flow_updates=updates
        )

        # RAFT returns successive refinements.
        # Use the final prediction.
        # Use the final iterative flow refinement.
        flow = predictions[-1]

        # Remove padding to restore original dimensions.
        flow = flow[:, :, :h, :w]

        return flow
