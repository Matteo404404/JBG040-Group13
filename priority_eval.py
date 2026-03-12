import torch
import numpy as np
import os
import matplotlib.pyplot as plt
import seaborn as sns
from pathlib import Path
from datetime import datetime
from sklearn.metrics import classification_report, confusion_matrix, f1_score

from dc1.image_dataset import ImageDataset
from dc1.batch_sampler import BatchSampler
from dc1.net import Net

DISEASE_NAMES = ["Atelectasis", "Effusion", "Infiltration",
                 "No Finding", "Nodule", "Pneumothorax"]

# Post-hoc optimal thresholds (from threshold_optimizer.py on epoch-25 weights)
THRESHOLDS = {0: 0.26, 1: 0.25, 2: 0.17, 3: 0.27, 4: 0.26, 5: 0.13}

# Clinical priority order: most dangerous to least dangerous
# 5=Pneumothorax, 2=Infiltration, 1=Effusion, 0=Atelectasis, 4=Nodule, 3=No Finding
PRIORITY_ORDER = [5, 2, 1, 0, 4, 3]


def apply_priority_thresholds(logits, thresholds, priority_order):
    """
    Instead of 'highest probability above threshold wins',
    use 'most clinically urgent class above threshold wins'.
    Pneumothorax is checked first, if its probability exceeds
    its threshold, it is predicted regardless of other classes.
    Falls back to argmax if no class exceeds its threshold.
    """
    probs = torch.softmax(logits, dim=1).cpu().numpy()
    preds = []
    for prob in probs:
        predicted = None
        for cls in priority_order:
            if prob[cls] >= thresholds[cls]:
                predicted = cls
                break
        preds.append(predicted if predicted is not None else int(np.argmax(prob)))
    return preds


def apply_standard_thresholds(logits, thresholds):
    """Original logic: highest probability above threshold wins."""
    probs = torch.softmax(logits, dim=1).cpu().numpy()
    preds = []
    for prob in probs:
        above = [i for i in range(len(prob)) if prob[i] >= thresholds[i]]
        preds.append(max(above, key=lambda i: prob[i]) if above else int(np.argmax(prob)))
    return preds


def load_model_and_logits(model_path):
    device = ("cuda" if torch.cuda.is_available()
              else "mps" if torch.backends.mps.is_available() else "cpu")
    model = Net(n_classes=6)
    model.load_state_dict(torch.load(model_path, map_location=device))
    model.to(device).eval()
    test_dataset = ImageDataset(
        Path("dc1/data/X_test.npy"), Path("dc1/data/Y_test.npy"), augment=False)
    sampler = BatchSampler(batch_size=100, dataset=test_dataset, balanced=False)
    all_logits, all_true = [], []
    with torch.no_grad():
        for x, y in sampler:
            all_logits.append(model(x.to(device)))
            all_true.extend(y.tolist())
    return torch.cat(all_logits, dim=0), np.array(all_true), device


def save_confusion_matrix(true, pred, title, filename, cmap="Blues"):
    cm = confusion_matrix(true, pred)
    cm_norm = cm.astype("float") / cm.sum(axis=1, keepdims=True)
    plt.figure(figsize=(10, 8))
    sns.heatmap(cm_norm, annot=True, fmt=".1%", cmap=cmap,
                xticklabels=DISEASE_NAMES, yticklabels=DISEASE_NAMES)
    plt.title(title)
    plt.ylabel("True Pathology")
    plt.xlabel("Predicted Pathology")
    plt.tight_layout()
    os.makedirs("artifacts", exist_ok=True)
    plt.savefig(f"artifacts/{filename}", dpi=150)
    plt.close()
    print(f"Saved: artifacts/{filename}")


def main():
    MODEL_PATH = "model_weights/sprint2_03_12_12_25.pth" #this is last run i did 
    logits, labels, device = load_model_and_logits(MODEL_PATH)
    print(f"Device: {device.upper()}  |  Test samples: {len(labels)}\n")

    #Baseline: pure argmax
    argmax_preds = torch.argmax(logits, dim=1).cpu().tolist()
    f1_argmax    = f1_score(labels, argmax_preds, average="macro", zero_division=0)
    print(f"BASELINE: Argmax  —  Macro F1 = {f1_argmax:.4f}")
    print(classification_report(labels, argmax_preds,
                                target_names=DISEASE_NAMES, zero_division=0))

    #Standard thresholds (highest-prob-above-threshold)
    std_preds = apply_standard_thresholds(logits, THRESHOLDS)
    f1_std    = f1_score(labels, std_preds, average="macro", zero_division=0)
    print(f"STANDARD THRESHOLDS (highest prob wins)  —  Macro F1 = {f1_std:.4f}")
    print(classification_report(labels, std_preds,
                                target_names=DISEASE_NAMES, zero_division=0))

    #Priority thresholds
    pri_preds = apply_priority_thresholds(logits, THRESHOLDS, PRIORITY_ORDER)
    f1_pri    = f1_score(labels, pri_preds, average="macro", zero_division=0)
    print(f"PRIORITY THRESHOLDS (clinical urgency order)  —  Macro F1 = {f1_pri:.4f}")
    print(f"Priority: Pneumothorax > Infiltration > Effusion > Atelectasis > Nodule > No Finding")
    print(classification_report(labels, pri_preds,
                                target_names=DISEASE_NAMES, zero_division=0))

    #Recall comparison table
    from sklearn.metrics import recall_score
    print(f"RECALL COMPARISON")
    print(f"{'Class':<15} {'Argmax':>8} {'Standard':>10} {'Priority':>10} {'Change':>8}")
    for i, c in enumerate(DISEASE_NAMES):
        r_arg = recall_score(labels, argmax_preds, labels=[i], average="macro", zero_division=0)
        r_std = recall_score(labels, std_preds,    labels=[i], average="macro", zero_division=0)
        r_pri = recall_score(labels, pri_preds,    labels=[i], average="macro", zero_division=0)
        delta = r_pri - r_std
        flag  = " <- IMPROVED" if delta > 0.02 else (" <- dropped" if delta < -0.02 else "")
        print(f"{c:<15} {r_arg:>7.1%} {r_std:>9.1%} {r_pri:>9.1%} {delta:>+7.1%}{flag}")

    #Confusion matrices
    ts = datetime.now().strftime("%m_%d_%H_%M")
    save_confusion_matrix(labels, std_preds,
                          "Confusion Matrix — Standard Thresholds (Highest Prob Wins)",
                          f"cm_standard_thresh_{ts}.png")
    save_confusion_matrix(labels, pri_preds,
                          "Confusion Matrix — Priority Thresholds (Clinical Urgency Order)",
                          f"cm_priority_thresh_{ts}.png")

    print("SUMMARY FOR SPRINT 2")
    print(f"Argmax macro F1:            {f1_argmax:.4f}")
    print(f"Standard thresh macro F1:   {f1_std:.4f}")
    print(f"Priority thresh macro F1:   {f1_pri:.4f}")


if __name__ == "__main__":
    main()
