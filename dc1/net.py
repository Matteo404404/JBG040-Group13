import torch
import torch.nn as nn

class Net(nn.Module):
    def __init__(self, n_classes: int) -> None:
        super(Net, self).__init__()

        # Custom 5-Block Deep CNN (VGG-Style)
        # We increase feature capacity while using Batch Norm to handle dark pixels
        
        self.features = nn.Sequential(
            # Block 1: 1x128x128 -> 32x64x64
            self._make_block(1, 32),
            # Block 2: 32x64x64 -> 64x32x32
            self._make_block(32, 64),
            # Block 3: 64x32x32 -> 128x16x16
            self._make_block(64, 128),
            # Block 4: 128x16x16 -> 256x8x8
            self._make_block(128, 256),
            # Block 5: 256x8x8 -> 512x4x4
            self._make_block(256, 512)
        )

        #Global Average Pooling 
        #Essential for preventing overfitting and preparing for Explainable AI (Grad-CAM)
        self.gap = nn.AdaptiveAvgPool2d(1)

        # Classification Head: Now only takes 512 features instead of millions
        self.classifier = nn.Sequential(
            nn.Dropout(p=0.4),
            nn.Linear(512, n_classes)
        )

    def _make_block(self, in_channels: int, out_channels: int) -> nn.Sequential:
        """Helper to cleanly build convolutional blocks with spatial preservation."""
        return nn.Sequential(
            nn.Conv2d(in_channels, out_channels, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.LeakyReLU(inplace=True),
            nn.Conv2d(out_channels, out_channels, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.LeakyReLU(inplace=True),
            nn.MaxPool2d(kernel_size=2, stride=2)
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.features(x)
        x = self.gap(x)           # Shape becomes (Batch, 512, 1, 1)
        x = x.view(x.size(0), -1) # Flatten to (Batch, 512)
        x = self.classifier(x)
        return x