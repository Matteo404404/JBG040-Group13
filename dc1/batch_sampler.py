import numpy as np
import random
import torch
from dc1.image_dataset import ImageDataset
from typing import Generator, Tuple


class BatchSampler:
    def __init__(self, batch_size: int, dataset: ImageDataset, balanced: bool = False) -> None:
        self.batch_size = batch_size
        self.dataset = dataset
        self.balanced = balanced

        if self.balanced:
            unique, counts = np.unique(self.dataset.targets, return_counts=True)
            indexes = []
            for i in range(len(unique)):
                indexes.append(
                    np.random.choice(
                        np.where(self.dataset.targets == i)[0],
                        size=counts.min(),
                        replace=False,
                    )
                )
            self.indexes = np.concatenate(indexes)
        else:
            self.indexes = list(range(len(dataset)))

    def __len__(self) -> int:
        return (len(self.indexes) // self.batch_size) + 1

    def shuffle(self) -> None:
        random.shuffle(self.indexes)

    def __iter__(self) -> Generator[Tuple[torch.Tensor, torch.Tensor], None, None]:
        self.shuffle()
        remaining = False

        for i in range(0, len(self.indexes), self.batch_size):
            if i + self.batch_size > len(self.indexes):
                remaining = True
                break
            X_batch = [self.dataset[self.indexes[k]][0] for k in range(i, i + self.batch_size)]
            Y_batch = [self.dataset[self.indexes[k]][1] for k in range(i, i + self.batch_size)]
            yield torch.stack(X_batch).float(), torch.tensor(Y_batch).long()

        if remaining:
            X_batch = [self.dataset[self.indexes[k]][0] for k in range(i, len(self.indexes))]
            Y_batch = [self.dataset[self.indexes[k]][1] for k in range(i, len(self.indexes))]
            yield torch.stack(X_batch).float(), torch.tensor(Y_batch).long()