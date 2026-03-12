import torch
import numpy as np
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

# Post-hoc optimal thresholds from threshold_optimizer.py
OPTIMAL_THRESHOLDS = {0: 0.26, 1: 0.25, 2: 0.17, 3: 0.27, 4: 0.26, 5: 0.13}

def apply_thresholds(logits, thresholds):
    probs = torch.softmax(logits, dim=1).cpu().numpy()
    preds = []
    for prob in probs:
        above = [i for i in range(len(prob)) if prob[i] >= thresholds[i]]
        if above:
            preds.append(max(above, key=lambda i: prob[i]))
        else:
            preds.append(int(np.argmax(prob)))
    return preds

def main():
    # load best-weights model
    MODEL_PATH = "model_weights/sprint2_03_12_12_25.pth"   #  saved file
    device = "cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu"
    model = Net(n_classes=6)
    model.load_state_dict(torch.load(MODEL_PATH, map_location=device))
    model.to(device)
    model.eval()
    print(f"Loaded: {MODEL_PATH}  |  Device: {device.upper()}")

    #run inference
    test_dataset = ImageDataset(Path("dc1/data/X_test.npy"), Path("dc1/data/Y_test.npy"), augment=False)
    test_sampler = BatchSampler(batch_size=100, dataset=test_dataset, balanced=False)

    all_logits, all_true = [], []
    with torch.no_grad():
        for x, y in test_sampler:
            all_logits.append(model(x.to(device)))
            all_true.extend(y.tolist())
    all_logits = torch.cat(all_logits, dim=0)

    #argmax evaluation
    argmax_preds = torch.argmax(all_logits, dim=1).cpu().tolist()
    print("\nARGMAX (best-weights model, epoch 25)")
    print(classification_report(all_true, argmax_preds,
                                target_names=DISEASE_NAMES, zero_division=0))

    #post-hoc optimal threshold evaluation
    thresh_preds = apply_thresholds(all_logits, OPTIMAL_THRESHOLDS)
    print("POST-HOC OPTIMAL THRESHOLDS")
    print(classification_report(all_true, thresh_preds,
                                target_names=DISEASE_NAMES, zero_division=0))
    f1 = f1_score(all_true, thresh_preds, average='macro', zero_division=0)
    print(f"Macro F1 (post-hoc thresholds, epoch-25 weights): {f1:.4f}")

    #confusion matrix — post-hoc thresholds
    os.makedirs("artifacts", exist_ok=True)
    ts  = datetime.now().strftime("%m_%d_%H_%M")
    cm  = confusion_matrix(all_true, thresh_preds)
    cm_norm = cm.astype("float") / cm.sum(axis=1, keepdims=True)

    plt.figure(figsize=(10, 8))
    sns.heatmap(cm_norm, annot=True, fmt=".1%", cmap="Blues",
                xticklabels=DISEASE_NAMES, yticklabels=DISEASE_NAMES)
    plt.title("Normalized Confusion Matrix (Post-Hoc Optimal Thresholds, Epoch-25 Weights)")
    plt.ylabel("True Pathology")
    plt.xlabel("Predicted Pathology")
    plt.tight_layout()
    plt.savefig(f"artifacts/confusion_matrix_final_{ts}.png", dpi=150)
    plt.close()
    print(f"\nSaved: artifacts/confusion_matrix_final_{ts}.png")

import os
if __name__ == "__main__":
    main()
