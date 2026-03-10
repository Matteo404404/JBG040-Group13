import torch
import torch.nn as nn
import torch.optim as optim
from torch.optim.lr_scheduler import ReduceLROnPlateau
from torchsummary import summary
from sklearn.metrics import precision_recall_curve
import torch.nn.functional as F

import os
import numpy as np
import argparse
from datetime import datetime
from pathlib import Path

import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import f1_score, confusion_matrix, classification_report

from dc1.batch_sampler import BatchSampler
from dc1.image_dataset import ImageDataset
from dc1.net import Net
from dc1.train_test import train_model, test_model
from dc1.early_stopping import EarlyStopping


DISEASE_NAMES = ["Atelectasis", "Effusion", "Infiltration", "No Finding", "Nodule", "Pneumothorax"]

# Disease-specific thresholds grounded in clinical risk profile:
# - Pneumothorax (5): life-threatening, immediate intervention -> low threshold (high sensitivity)
# - Nodule (4): 95% benign, over-diagnosis causes unnecessary biopsies -> higher threshold
# - No Finding (3): healthy patients, must not be suppressed -> standard threshold
# - Others: moderate severity, balanced thresholds
CLINICAL_THRESHOLDS = {
    0: 0.45,  # Atelectasis   - moderate risk, surgery possible
    1: 0.45,  # Effusion      - moderate risk, treatment varies
    2: 0.45,  # Infiltration  - moderate, antibiotics usually sufficient
    3: 0.35,  # No Finding    - lowered: prevent suppression of healthy class
    4: 0.55,  # Nodule        - raised: 95% benign, avoid unnecessary biopsy anxiety
    5: 0.30,  # Pneumothorax  - lowest: missing = potentially fatal
}


def apply_clinical_thresholds(logits: torch.Tensor, thresholds: dict) -> torch.Tensor:
    """
    Applies per-class probability thresholds instead of argmax.
    A class is predicted if its softmax probability exceeds the threshold.
    If multiple classes exceed threshold, highest probability wins.
    If none exceed threshold, falls back to argmax.
    Directly addresses ethical RQ: disease-specific risk calibration.
    """
    probs = torch.softmax(logits, dim=1).cpu().numpy()
    preds = []
    for prob in probs:
        above = [i for i in range(len(prob)) if prob[i] >= thresholds[i]]
        if above:
            preds.append(max(above, key=lambda i: prob[i]))
        else:
            preds.append(int(np.argmax(prob)))
    return preds


def compute_class_weights(targets: np.ndarray, n_classes: int, device: str) -> torch.Tensor:
    """
    Sqrt smoothed weights with a tighter clip range.
    Floor 0.7 lets minority classes retain meaningful penalty
    without completely suppressing majority gradient.
    """
    class_counts = np.bincount(targets, minlength=n_classes).astype(float)
    smoothed = np.sqrt(class_counts)
    weights = 1.0 / smoothed
    weights = weights / weights.sum() * n_classes
    weights = np.clip(weights, 0.7, 2.0)  # floor 0.7, cap 2.0
    weights = weights / weights.sum() * n_classes
    return torch.tensor(weights, dtype=torch.float).to(device)


def main(args: argparse.Namespace) -> None:
    print("\nSPRINT 2: Cost-Sensitive Learning & Disease-Specific Threshold Evaluation\n")

    # Data 
    train_dataset = ImageDataset(
        Path("dc1/data/X_train.npy"), Path("dc1/data/Y_train.npy"), augment=True
    )
    test_dataset = ImageDataset(
        Path("dc1/data/X_test.npy"), Path("dc1/data/Y_test.npy"), augment=False
    )
    print("Data Augmentation: ON (train) | CLAHE: ON (train + test)")

    # Model 
    device = "cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu"
    model = Net(n_classes=6).to(device)
    print(f"Device: {device.upper()}")
    summary(model, (1, 128, 128), device=device)

    # Class Weights
    weights = compute_class_weights(train_dataset.targets, n_classes=6, device=device)
    print("\nSmoothed + Clipped Class Weights:")
    for name, w in zip(DISEASE_NAMES, weights.cpu().numpy()):
        print(f"  {name:<15}: {w:.4f}")

    #Loss, Optimizer, Scheduler
    loss_function = nn.CrossEntropyLoss(weight=weights)
    optimizer = optim.AdamW(model.parameters(), lr=0.001, weight_decay=1e-3)
    scheduler = ReduceLROnPlateau(optimizer, mode='min', factor=0.5, patience=5)
    early_stopper = EarlyStopping(patience=10, delta=0.001)
    
    #Samplers 
    train_sampler = BatchSampler(batch_size=args.batch_size, dataset=train_dataset, balanced=False)
    test_sampler = BatchSampler(batch_size=100, dataset=test_dataset, balanced=False)

    #Tracking 
    mean_losses_train = []
    mean_losses_test = []
    macro_f1_scores = []
    macro_f1_threshold_scores = []
    final_true = []
    final_pred_argmax = []
    final_pred_thresh = []
    final_logits = None

    #Training Loop
    for e in range(args.nb_epochs):
        lr = optimizer.param_groups[0]['lr']
        print(f"\nEpoch {e+1}/{args.nb_epochs} | LR: {lr:.6f}")

        t_losses = train_model(model, train_sampler, optimizer, loss_function, device)
        avg_t = sum(t_losses) / len(t_losses)
        mean_losses_train.append(avg_t.detach().cpu().item())
        print(f"  Train Loss : {avg_t:.4f}")

        v_losses, true_labels, pred_labels = test_model(model, test_sampler, loss_function, device)
        avg_v = sum(v_losses) / len(v_losses)
        mean_losses_test.append(avg_v.detach().cpu().item())
        print(f"  Test Loss  : {avg_v:.4f}")

        # Standard argmax F1
        f1 = f1_score(true_labels, pred_labels, average='macro', zero_division=0)
        macro_f1_scores.append(f1)
        print(f"  Macro F1 (argmax)    : {f1:.4f}")

        # Threshold-adjusted F1 — collect logits for threshold eval
        # Re-run test pass to get raw logits for threshold application
        model.eval()
        all_logits = []
        all_true = []
        with torch.no_grad():
            for x, y in test_sampler:
                x = x.to(device)
                logits = model(x)
                all_logits.append(logits)
                all_true.extend(y.tolist())
        all_logits = torch.cat(all_logits, dim=0)
        thresh_preds = apply_clinical_thresholds(all_logits, CLINICAL_THRESHOLDS)
        f1_thresh = f1_score(all_true, thresh_preds, average='macro', zero_division=0)
        macro_f1_threshold_scores.append(f1_thresh)
        print(f"  Macro F1 (threshold) : {f1_thresh:.4f}")

        scheduler.step(avg_v)
        early_stopper(-avg_v.item(), model)
        if early_stopper.early_stop:
            print(f"\n  Early stopping triggered at epoch {e+1}.")
            break

        final_true = all_true
        final_pred_argmax = pred_labels
        final_pred_thresh = thresh_preds
        final_logits = all_logits
    # Restore best weights
    early_stopper.restore(model)

    # Final Report 
    print("FINAL EVALUATION REPORT")
    print("\nPer-Class Performance (Argmax vs Clinical Threshold):")
    print(classification_report(
        final_true, final_pred_thresh,
        target_names=DISEASE_NAMES, zero_division=0
    ))

    # Artifacts
    os.makedirs("artifacts", exist_ok=True)
    os.makedirs("model_weights", exist_ok=True)
    ts = datetime.now().strftime("%m_%d_%H_%M")
    torch.save(model.state_dict(), f"model_weights/sprint2_{ts}.pth")

    # Plot 1: Loss + F1 curves (argmax vs threshold)
    fig, ax1 = plt.subplots(figsize=(12, 6))
    ax2 = ax1.twinx()
    ax1.plot(mean_losses_train, 'b-', label='Train Loss', linewidth=2)
    ax1.plot(mean_losses_test, 'r-', label='Test Loss', linewidth=2)
    ax2.plot(macro_f1_scores, 'g--', label='F1 (argmax)', linewidth=2)
    ax2.plot(macro_f1_threshold_scores, 'm--', label='F1 (clinical threshold)', linewidth=2)
    ax1.set_xlabel('Epoch', fontsize=12)
    ax1.set_ylabel('Loss', fontsize=12)
    ax2.set_ylabel('Macro F1', fontsize=12)
    ax1.legend(loc='upper right')
    ax2.legend(loc='lower right')
    plt.title('Sprint 2: Training Convergence & F1 (Argmax vs Clinical Threshold)', fontsize=13)
    plt.tight_layout()
    plt.savefig(f"artifacts/learning_curve_{ts}.png", dpi=150)
    plt.close()

    # Plot 2: Confusion matrix — threshold predictions
    cm = confusion_matrix(final_true, final_pred_thresh)
    cm_norm = cm.astype('float') / cm.sum(axis=1, keepdims=True)
    plt.figure(figsize=(10, 8))
    sns.heatmap(cm_norm, annot=True, fmt='.1%', cmap='Blues',
                xticklabels=DISEASE_NAMES, yticklabels=DISEASE_NAMES)
    plt.title('Normalized Confusion Matrix (Clinical Thresholds)')
    plt.ylabel('True Pathology')
    plt.xlabel('Predicted Pathology')
    plt.tight_layout()
    plt.savefig(f"artifacts/confusion_matrix_thresh_{ts}.png", dpi=150)
    plt.close()

    # Plot 3: Confusion matrix — argmax (for ablation comparison)
    cm2 = confusion_matrix(final_true, final_pred_argmax)
    cm2_norm = cm2.astype('float') / cm2.sum(axis=1, keepdims=True)
    plt.figure(figsize=(10, 8))
    sns.heatmap(cm2_norm, annot=True, fmt='.1%', cmap='Oranges',
                xticklabels=DISEASE_NAMES, yticklabels=DISEASE_NAMES)
    plt.title('Normalized Confusion Matrix (Argmax — Baseline)')
    plt.ylabel('True Pathology')
    plt.xlabel('Predicted Pathology')
    plt.tight_layout()
    plt.savefig(f"artifacts/confusion_matrix_argmax_{ts}.png", dpi=150)
    plt.close()


    #plot 4
    probs = F.softmax(all_logits, dim=1).cpu().numpy()
    all_true_np = np.array(all_true)

    fig, axes = plt.subplots(2, 3, figsize=(15, 10))
    for i, (name, ax) in enumerate(zip(DISEASE_NAMES, axes.flatten())):
        precision, recall, thresholds = precision_recall_curve(
            (all_true_np == i).astype(int), probs[:, i]
        )
        ax.plot(recall, precision, linewidth=2)
        ax.axvline(x=0.7, color='r', linestyle='--', alpha=0.5, label='Target recall')
        ax.set_title(f'{name} (threshold={CLINICAL_THRESHOLDS[i]})')
        ax.set_xlabel('Recall')
        ax.set_ylabel('Precision')
        ax.legend()

    plt.suptitle('Precision-Recall Curves by Disease Class', fontsize=14)
    plt.tight_layout()
    plt.savefig(f"artifacts/pr_curves_{ts}.png", dpi=150)
    plt.close()

    print(f"\nArtifacts saved to artifacts/ | Weights saved to model_weights/")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--nb_epochs", default=40, type=int)
    parser.add_argument("--batch_size", default=32, type=int)
    parser.add_argument("--balanced_batches", default=False, type=bool)
    args = parser.parse_args()
    main(args)