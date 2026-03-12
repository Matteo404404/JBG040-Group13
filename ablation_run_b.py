import torch
import torch.nn as nn
import torch.optim as optim
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import os
from pathlib import Path
from datetime import datetime
from sklearn.metrics import f1_score, confusion_matrix, classification_report

from dc1.batch_sampler import BatchSampler
from dc1.image_dataset import ImageDataset
from dc1.net import Net
from dc1.train_test import train_model, test_model

DISEASE_NAMES = ["Atelectasis", "Effusion", "Infiltration", "No Finding", "Nodule", "Pneumothorax"]

train_dataset = ImageDataset(Path("dc1/data/X_train.npy"), Path("dc1/data/Y_train.npy"), augment=False)
test_dataset  = ImageDataset(Path("dc1/data/X_test.npy"),  Path("dc1/data/Y_test.npy"),  augment=False)

device = "cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu"
model  = Net(n_classes=6).to(device)

# SQRT SMOOTHED — NO CLIP 

class_counts = np.bincount(train_dataset.targets).astype(float)
smoothed     = np.sqrt(class_counts)           # sublinear compression
weights      = 1.0 / smoothed                  
weights      = weights / weights.sum() * 6     # normalize to sum=6

print("\nRun B — Sqrt Weights, No Clip")
print(f"  Max/min weight ratio: {weights.max()/weights.min():.2f}x")
for name, w in zip(DISEASE_NAMES, weights):
    print(f"  {name:<15}: {w:.4f}")

class_weights = torch.tensor(weights, dtype=torch.float).to(device)
loss_function = nn.CrossEntropyLoss(weight=class_weights)
optimizer     = optim.AdamW(model.parameters(), lr=0.001, weight_decay=1e-3)

train_sampler = BatchSampler(batch_size=32,  dataset=train_dataset, balanced=False)
test_sampler  = BatchSampler(batch_size=100, dataset=test_dataset,  balanced=False)

for e in range(20):
    print(f"\nEpoch {e+1}/20")
    train_model(model, train_sampler, optimizer, loss_function, device)
    _, true_labels, pred_labels = test_model(model, test_sampler, loss_function, device)
    f1 = f1_score(true_labels, pred_labels, average='macro', zero_division=0)
    print(f"  Macro F1: {f1:.4f}")

print("EXPERIMENT B — FINAL REPORT")
print(classification_report(true_labels, pred_labels, target_names=DISEASE_NAMES, zero_division=0))

os.makedirs("artifacts", exist_ok=True)
ts = datetime.now().strftime("%m_%d_%H_%M")
cm      = confusion_matrix(true_labels, pred_labels)
cm_norm = cm.astype("float") / cm.sum(axis=1, keepdims=True)

plt.figure(figsize=(10, 8))
sns.heatmap(cm_norm, annot=True, fmt=".1%", cmap="Reds",
            xticklabels=DISEASE_NAMES, yticklabels=DISEASE_NAMES)
plt.title("Experiment B: Sqrt Weights, No Clip — Majority Class Suppression")
plt.ylabel("True Pathology")
plt.xlabel("Predicted Pathology")
plt.tight_layout()
plt.savefig(f"artifacts/ablation_run_b_{ts}.png", dpi=150)
plt.close()
print(f"Saved: artifacts/ablation_run_b_{ts}.png")
