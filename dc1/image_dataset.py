import numpy as np
import torch
import cv2  
from typing import Tuple
from pathlib import Path
import torchvision.transforms as T

class ImageDataset:
    def __init__(self, x: Path, y: Path, augment: bool = False, use_clahe: bool = True) -> None:
        self.targets = np.load(y)
        self.imgs = np.load(x)
        self.augment = augment
        self.use_clahe = use_clahe
        
        # Medical Standard: CLAHE
        if self.use_clahe:
            self.clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
        
        # Geometric Augmentation
        if self.augment:
            self.transform = T.Compose([
                T.RandomHorizontalFlip(p=0.5),
                T.RandomAffine(degrees=10, translate=(0.05, 0.05), scale=(0.95, 1.05))
            ])
        else:
            self.transform = None

    def __len__(self) -> int:
        return len(self.targets)

    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, np.ndarray]:
        #Get the raw image as uint8
        img_np = self.imgs[idx].astype(np.uint8)
        
        # If the image is shape (1, 128, 128), squeeze it to (128, 128) 
        if img_np.ndim == 3 and img_np.shape[0] == 1:
            img_np = img_np.squeeze(0)
            
        # Apply CLAHE (only on 8-bit 2D image)
        if self.use_clahe:
            img_np = self.clahe.apply(img_np)
            
        # Convert to float and scale to [0, 1]
        image = torch.from_numpy(img_np / 255.0).float()
        
        # Add channel dimension back for PyTorch (1, 128, 128)
        image = image.unsqueeze(0)
        
        #Apply geometric transforms if needed
        if self.transform:
            image = self.transform(image)
            
        label = self.targets[idx]
        return image, label