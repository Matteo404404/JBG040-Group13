import numpy as np
import torch
import cv2
from typing import Tuple
from pathlib import Path
import torchvision.transforms as T

class ImageDataset:
    def __init__(
        self,
        x: Path,
        y: Path,
        augment: bool = False,
        use_clahe: bool = True,
        enhanced_aug: bool = False,
        mode: str = "all",
    ) -> None:
        self.targets = np.load(y)
        self.imgs = np.load(x)
        self.augment = augment
        self.use_clahe = use_clahe
        self.enhanced_aug = enhanced_aug

        # Logic for Experiment J (Hierarchical Cascade)
        if mode == "binary":
            # 0: No Finding, 1: Any Disease
            new_targets = np.ones_like(self.targets)
            new_targets[self.targets == 3] = 0
            self.targets = new_targets
        elif mode == "specialist":
            # Train only on diseased images
            sick_mask = self.targets != 3
            self.imgs = self.imgs[sick_mask]
            targets_sick = self.targets[sick_mask]
            mapping = {0: 0, 1: 1, 2: 2, 4: 3, 5: 4}
            self.targets = np.array([mapping[t] for t in targets_sick])

        if self.use_clahe:
            self.clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))

    def __len__(self) -> int:
        return len(self.targets)

    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, np.ndarray]:
        img_np = self.imgs[idx].astype(np.uint8)

        if img_np.ndim == 3 and img_np.shape[0] == 1:
            img_np = img_np.squeeze(0)

        if self.use_clahe:
            img_np = self.clahe.apply(img_np)

        image = torch.from_numpy(img_np / 255.0).float()
        image = image.unsqueeze(0)

        # Standard augmentation for Sprint 3
        if self.augment:
            transforms = [
                T.RandomHorizontalFlip(p=0.5),
                T.RandomAffine(degrees=10, translate=(0.05, 0.05), scale=(0.95, 1.05)),
            ]
            # Additional transforms for 'enhanced' mode
            if self.enhanced_aug:
                transforms.extend([
                    T.ColorJitter(brightness=0.15, contrast=0.15),
                    T.RandomErasing(p=0.3, scale=(0.02, 0.1), ratio=(0.3, 3.3), value=0),
                ])
            image = T.Compose(transforms)(image)

        return image, self.targets[idx]