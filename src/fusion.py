# Temporal convolutional classifier for concatenated multimodal frame features.

import torch
import torch.nn as nn


class FusionTemporalCNN(nn.Module):

    def __init__(self, input_dim, num_classes=13):

        super().__init__()

        # Preserve sequence length with padding while learning local motion patterns.
        self.temporal = nn.Sequential(

            nn.Conv1d(
                input_dim, 128,
                kernel_size=3, padding=1
            ),

            nn.BatchNorm1d(128),
            nn.ReLU(),

            nn.Conv1d(
                128, 128,
                kernel_size=5, padding=2
            ),

            nn.BatchNorm1d(128),
            nn.ReLU()
        )

        self.classifier = nn.Sequential(
            nn.Dropout(0.3),
            nn.Linear(256, num_classes)
        )

    def forward(self, x):

        # [B, T, D] -> [B, D, T]
        x = x.transpose(1, 2)

        x = self.temporal(x)

        # Pool average and peak activations over time to form a fixed-size video embedding.
        mean = x.mean(dim=2)
        maximum = x.max(dim=2).values

        x = torch.cat(
            [mean, maximum], dim=1
        )

        return self.classifier(x)
