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
    losses =[]
    model.train()
    # Added "desc"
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
    
    # Tracking variables for Clinical Sensitivity (Recall)
    correct_per_class =[0] * 6
    total_per_class = [0] * 6
    disease_map = {0: "Atelectasis", 1: "Effusion", 2: "Infiltration", 
                   3: "No Finding", 4: "Nodule", 5: "Pneumothorax"}

    with torch.no_grad():
        for (x, y) in tqdm(test_sampler, desc="Testing"):
            x = x.to(device)
            y = y.to(device)
            
            prediction = model.forward(x)
            loss = loss_function(prediction, y)
            losses.append(loss)
            
            # correct predictions for the report
            _, predicted = torch.max(prediction, 1)
            for label, pred in zip(y, predicted):
                if label == pred:
                    correct_per_class[label] += 1
                total_per_class[label] += 1

    # Print the clinical sensitivity Report to the terminal
    
    print(f"{'DISEASE CATEGORY':<18} | {'SENSITIVITY (RECALL)':<20}")
    for i in range(6):
        if total_per_class[i] > 0:
            sensitivity = 100 * correct_per_class[i] / total_per_class[i]
            # Shows percentage AND the raw numbers 
            print(f"{disease_map[i]:<18} | {sensitivity:>6.2f}%  ({correct_per_class[i]}/{total_per_class[i]})")
        else:
            print(f"{disease_map[i]:<18} | {'N/A (0 samples)':>18}")
            
    return losses