import torch
import torch.nn as nn


class CNN(nn.Module):
    def __init__(self, num_classes, device='cuda' if torch.cuda.is_available() else 'cpu'):
        super().__init__()
        self.device = device

        self.encoder = nn.Sequential(
            # Block 1
            nn.Conv2d(3, 32, 3, padding=1),
            nn.BatchNorm2d(32),
            nn.ReLU(),
            nn.MaxPool2d(2),           # 32x32 -> 16x16

            # Block 2
            nn.Conv2d(32, 64, 3, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(),
            nn.MaxPool2d(2),           # 16x16 -> 8x8

            # Block 3
            nn.Conv2d(64, 128, 3, padding=1),
            nn.BatchNorm2d(128),
            nn.ReLU(),
            nn.MaxPool2d(2),           # 8x8 -> 4x4

            # Block 4
            nn.Conv2d(128, 256, 3, padding=1),
            nn.BatchNorm2d(256),
            nn.ReLU(),
            nn.AdaptiveAvgPool2d(1),   # -> 1x1x256
        ).to(device)

        self.dropout = nn.Dropout(0.3).to(device)
        self.fc = nn.Linear(256, num_classes).to(device)

    def forward(self, x, return_feat=False):
        x = x.to(self.device)
        feat = self.encoder(x).flatten(1)    # (B, 256)
        feat = self.dropout(feat)
        out = self.fc(feat)
        return (out, feat) if return_feat else out