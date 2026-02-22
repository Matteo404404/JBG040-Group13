from tqdm import tqdm
import torch
from dc1.net import Net
from dc1.batch_sampler import BatchSampler
from typing import Callable, List

def train_model(
        model: Net,
        train_sampler: BatchSampler,
        optimizer: torch.optim.Optimizer,
        loss_function: Callable[..., torch.Tensor],
        device: str,
) -> List[torch.Tensor]:
    losses = []
    model.train()
    for batch in tqdm(train_sampler, desc="Training"):
        x, y = batch
        x, y = x.to(device), y.to(device)
        predictions = model.forward(x)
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
) -> List[torch.Tensor]:
    model.eval()
    losses = []
    
    # Per-class tracking for Clinical Sensitivity Report
    correct_per_class = [0] * 6
    total_per_class = [0] * 6
    disease_map = {0: "Atelectasis", 1: "Effusion", 2: "Infiltration", 
                   3: "No Finding", 4: "Nodule", 5: "Pneumothorax"}

    with torch.no_grad():
        for (x, y) in tqdm(test_sampler, desc="Testing"):
            x, y = x.to(device), y.to(device)
            prediction = model.forward(x)
            loss = loss_function(prediction, y)
            losses.append(loss)
            
            # Calculate metrics
            _, predicted = torch.max(prediction, 1)
            for label, pred in zip(y, predicted):
                if label == pred:
                    correct_per_class[label] += 1
                total_per_class[label] += 1

    # Print the report for the Technical Analysis
    print(f"{'DISEASE':<20} | {'SENSITIVITY (RECALL)':<20}")
    for i in range(6):
        if total_per_class[i] > 0:
            sens = 100 * correct_per_class[i] / total_per_class[i]
            print(f"{disease_map[i]:<20} | {sens:>18.2f}%")
    print("="*40 + "\n")
            
    return losses