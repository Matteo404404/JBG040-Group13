import torch
import torch.nn as nn
from torchvision.models import resnet18

class Net(nn.Module):
    def __init__(self, n_classes: int) -> None:
        super(Net, self).__init__()
        
        # Load the ResNet-18 architecture structure
        # weights=None ensures we learn from data
        self.model = resnet18(weights=None)

        # Adaptation for 1-channel Grayscale X-rays
        # Original ResNet expects RGB
        self.model.conv1 = nn.Conv2d(
            in_channels=1, 
            out_channels=64, 
            kernel_size=7, 
            stride=2, 
            padding=3, 
            bias=False
        )

        # Adaptation for our 6 labels
        # num_ftrs is 512 for ResNet-18
        num_ftrs = self.model.fc.in_features 
        self.model.fc = nn.Sequential(
            nn.Dropout(p=0.3),
            nn.Linear(num_ftrs, n_classes)
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # ResNet handles global average pooling and flattening
        return self.model(x)