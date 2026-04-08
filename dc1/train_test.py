from tqdm import tqdm
import torch
from dc1.net import Net
from dc1.batch_sampler import BatchSampler
from typing import Callable, List, Tuple

# Train and test functions for the CNN-based chest X-ray classifier

def train_model(
    model: Net,
    train_sampler: BatchSampler,
    optimizer: torch.optim.Optimizer,
    loss_function: Callable[..., torch.Tensor],
    device: str,
) -> List[torch.Tensor]:
    losses = []
    model.train()

    for x, y in tqdm(train_sampler, desc="Training"):
        x, y = x.to(device), y.to(device)
        predictions = model(x)
        loss = loss_function(predictions, y)
        losses.append(loss)
        
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

    return losses

def test_model(
    model: Net,
    test_sampler: BatchSampler,
    loss_function: Callable[..., torch.Tensor],
    device: str,
) -> Tuple[List[torch.Tensor], List[int], List[int]]:
    model.eval()
    losses = []
    all_true_labels = []
    all_pred_labels = []

    with torch.no_grad():
        for x, y in tqdm(test_sampler, desc="Testing"):
            x, y = x.to(device), y.to(device)
            predictions = model(x)
            loss = loss_function(predictions, y)
            losses.append(loss)
            
            _, predicted = torch.max(predictions, 1)
            all_true_labels.extend(y.cpu().tolist())
            all_pred_labels.extend(predicted.cpu().tolist())

    return losses, all_true_labels, all_pred_labels