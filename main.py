import torch
import torch.nn as nn
import torch.optim as optim
from torchsummary import summary
import matplotlib.pyplot as plt
import os
import argparse
from datetime import datetime
from pathlib import Path
from typing import List

# Our imports
from dc1.batch_sampler import BatchSampler
from dc1.image_dataset import ImageDataset
from dc1.net import Net
from dc1.train_test import train_model, test_model

def main(args: argparse.Namespace) -> None:
    print("Group 13: Starting ResNet-18 Clinical Baseline")

    # Data Loading 
    train_x = Path("dc1/data/X_train.npy")
    train_y = Path("dc1/data/Y_train.npy")
    test_x = Path("dc1/data/X_test.npy")
    test_y = Path("dc1/data/Y_test.npy")



    train_dataset = ImageDataset(train_x, train_y)
    test_dataset = ImageDataset(test_x, test_y)

    # Model Initialization
    model = Net(n_classes=6)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model.to(device)
    print(f"Hardware Accelerator: {device.upper()}")
    summary(model, (1, 128, 128), device=device)

    #Optimizer Upgrade, Adam with Weight Decay to go against overfitting
    optimizer = optim.Adam(model.parameters(), lr=0.0001, weight_decay=1e-4)
    loss_function = nn.CrossEntropyLoss()

    train_sampler = BatchSampler(batch_size=args.batch_size, dataset=train_dataset, balanced=args.balanced_batches)
    test_sampler = BatchSampler(batch_size=100, dataset=test_dataset, balanced=args.balanced_batches)

    mean_losses_train: List[float] = []
    mean_losses_test: List[float] = []
    
    #Training Loop
    for e in range(args.nb_epochs):
        print(f"\nEpoch {e+1}/{args.nb_epochs}")
        
        # Training
        t_losses = train_model(model, train_sampler, optimizer, loss_function, device)
        avg_t = sum(t_losses) / len(t_losses)
        mean_losses_train.append(avg_t.detach().item())
        print(f"Train Loss: {avg_t:.4f}")

        # Testing (The Sensitivity Report is printed inside this function)
        v_losses = test_model(model, test_sampler, loss_function, device)
        avg_v = sum(v_losses) / len(v_losses)
        mean_losses_test.append(avg_v.detach().item())
        print(f"Test Loss: {avg_v:.4f}")

    #Robust Artifact Saving
    now = datetime.now()
    ts = f"{now.month:02}_{now.day:02}_{now.hour:02}_{now.minute:02}"
    
    # Save Weights
    os.makedirs("model_weights", exist_ok=True)
    torch.save(model.state_dict(), f"model_weights/resnet_run_{ts}.pth")

    # Save Plot
    os.makedirs("artifacts", exist_ok=True)
    try:
        plt.figure(figsize=(10, 6))
        plt.plot(range(1, len(mean_losses_train) + 1), mean_losses_train, label="Train Loss", color='blue')
        plt.plot(range(1, len(mean_losses_test) + 1), mean_losses_test, label="Test Loss", color='red')
        plt.title(f"Technical Analysis: ResNet-18 Learning Profile ({ts})")
        plt.xlabel("Epoch")
        plt.ylabel("Loss")
        plt.legend()
        plt.grid(True)
        plt.savefig(f"artifacts/resnet_run_{ts}.png")
        print(f"SUCCESS")
    except Exception as err:
        print(f"Plotting error: {err}")

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--nb_epochs", default=15, type=int)
    parser.add_argument("--batch_size", default=32, type=int)
    parser.add_argument("--balanced_batches", default=True, type=bool)
    args = parser.parse_args()
    main(args)