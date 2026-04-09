import torch
import torch.nn as nn

class ResidualBlock(nn.Module):
    # Simple residual block for Experiment E
    def __init__(self, channels: int) -> None:
        super().__init__()
        self.block = nn.Sequential(
            nn.Conv2d(channels, channels, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(channels),
            nn.LeakyReLU(inplace=True),
            nn.Conv2d(channels, channels, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(channels),
        )
        self.relu = nn.LeakyReLU(inplace=True)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.relu(x + self.block(x))

class Net(nn.Module):
    def __init__(self, n_classes: int, use_residual: bool = False) -> None:
        super(Net, self).__init__()
        self.use_residual = use_residual

        # 5 block VGG-style architecture
        self.features = nn.Sequential(
            self._make_block(1, 32),
            self._make_block(32, 64),
            self._make_block(64, 128),
            self._make_block(128, 256),
            self._make_block(256, 512)
        )

        # Global Average Pooling for Grad-CAM support
        self.gap = nn.AdaptiveAvgPool2d(1)

        self.classifier = nn.Sequential(
            nn.Dropout(p=0.4),
            nn.Linear(512, n_classes)
        )

    def _make_block(self, in_channels: int, out_channels: int) -> nn.Sequential:
        layers = [
            nn.Conv2d(in_channels, out_channels, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.LeakyReLU(inplace=True),
            nn.Conv2d(out_channels, out_channels, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.LeakyReLU(inplace=True),
        ]
        if self.use_residual:
            layers.append(ResidualBlock(out_channels))
        layers.append(nn.MaxPool2d(kernel_size=2, stride=2))
        return nn.Sequential(*layers)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.features(x)
        x = self.gap(x)
        x = x.view(x.size(0), -1)
        x = self.classifier(x)
        return x