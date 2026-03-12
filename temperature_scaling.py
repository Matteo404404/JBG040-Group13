import torch
import torch.nn as nn
import numpy as np
import os
import matplotlib.pyplot as plt
from scipy.optimize import minimize_scalar
from sklearn.metrics import f1_score, classification_report, precision_recall_curve
from sklearn.calibration import calibration_curve
from pathlib import Path
from datetime import datetime

from dc1.image_dataset import ImageDataset
from dc1.batch_sampler import BatchSampler
from dc1.net import Net

DISEASE_NAMES = ["Atelectasis", "Effusion", "Infiltration",
                 "No Finding", "Nodule", "Pneumothorax"]

CLINICAL_BETAS = {0: 1.0, 1: 1.0, 2: 1.5, 3: 1.0, 4: 0.5, 5: 2.0}
FN_RISK = {0: "Moderate", 1: "Moderate", 2: "High",
           3: "Low",      4: "Low-Med",  5: "Critical"}
FP_RISK = {0: "Moderate", 1: "Moderate", 2: "Low",
           3: "Moderate", 4: "High",     5: "Moderate"}


def load_logits(model_path):
    device = ("cuda" if torch.cuda.is_available()
              else "mps" if torch.backends.mps.is_available() else "cpu")
    model = Net(n_classes=6)
    model.load_state_dict(torch.load(model_path, map_location=device))
    model.to(device)
    model.eval()
    test_dataset = ImageDataset(
        Path("dc1/data/X_test.npy"), Path("dc1/data/Y_test.npy"), augment=False)
    sampler = BatchSampler(batch_size=100, dataset=test_dataset, balanced=False)
    all_logits, all_true = [], []
    with torch.no_grad():
        for x, y in sampler:
            all_logits.append(model(x.to(device)))
            all_true.extend(y.tolist())
    return torch.cat(all_logits, dim=0).cpu(), np.array(all_true)


def fit_temperature(logits, labels):
    labels_t = torch.tensor(labels).long()
    def nll(T):
        return nn.CrossEntropyLoss()(logits / T, labels_t).item()
    result = minimize_scalar(nll, bounds=(0.1, 10.0), method="bounded")
    return result.x


def apply_thresholds(probs, thresholds):
    preds = []
    for prob in probs:
        above = [i for i in range(len(prob)) if prob[i] >= thresholds[i]]
        preds.append(max(above, key=lambda i: prob[i]) if above else int(np.argmax(prob)))
    return preds


def find_optimal_thresholds(probs, labels):
    thresholds = {}
    print("\nOptimal thresholds (on temperature-scaled probabilities):")
    print(f"  {'Disease':<15} {'Beta':>5} {'Threshold':>10} {'Precision':>10} {'Recall':>8}")
    for i in range(6):
        beta  = CLINICAL_BETAS[i]
        y_bin = (labels == i).astype(int)
        prec, rec, thresh_vals = precision_recall_curve(y_bin, probs[:, i])
        num     = (1 + beta**2) * (prec[:-1] * rec[:-1])
        den     = (beta**2 * prec[:-1]) + rec[:-1]
        f_scores = np.divide(num, den, out=np.zeros_like(num), where=den != 0)
        best    = np.argmax(f_scores)
        thresholds[i] = thresh_vals[best]
        print(f"  {DISEASE_NAMES[i]:<15} {beta:>5} "
              f"{thresh_vals[best]:>10.4f} "
              f"{prec[best]:>10.1%} {rec[best]:>8.1%}  "
              f"FN={FN_RISK[i]}  FP={FP_RISK[i]}")
    return thresholds


def plot_calibration_comparison(probs_before, probs_after, labels, T, ts):
    fig, axes = plt.subplots(2, 3, figsize=(15, 10))
    axes = axes.flatten()
    for i, (name, ax) in enumerate(zip(DISEASE_NAMES, axes)):
        y_bin = (labels == i).astype(int)
        fb, mb = calibration_curve(y_bin, probs_before[:, i], n_bins=10)
        fa, ma = calibration_curve(y_bin, probs_after[:,  i], n_bins=10)
        ax.plot([0, 1], [0, 1], "k--", label="Perfect")
        ax.plot(mb, fb, "b-o", label="Before (T=1.0)")
        ax.plot(ma, fa, "r-s", label=f"After  (T={T:.3f})")
        ax.set_title(name)
        ax.set_xlabel("Mean Predicted Probability")
        ax.set_ylabel("Fraction of Positives")
        ax.legend(fontsize=8)
        ax.grid(alpha=0.3)
    plt.suptitle(f"Calibration: Before vs After Temperature Scaling  (T={T:.4f})", fontsize=13)
    plt.tight_layout()
    os.makedirs("artifacts", exist_ok=True)
    plt.savefig(f"artifacts/calibration_temp_{ts}.png", dpi=150)
    plt.close()
    print(f"\nSaved: artifacts/calibration_temp_{ts}.png")


def main():
    MODEL_PATH = "model_weights/sprint2_03_12_12_25.pth"
    print(f"Loading: {MODEL_PATH}")
    logits, labels = load_logits(MODEL_PATH)

    #baseline 
    probs_base = torch.softmax(logits, dim=1).numpy()
    f1_base    = f1_score(labels, np.argmax(probs_base, axis=1),
                          average="macro", zero_division=0)
    print(f"\nBaseline argmax Macro F1 (no temperature): {f1_base:.4f}")

    #fit temperature 
    T = fit_temperature(logits, labels)
    print(f"Optimal temperature T = {T:.4f}")
    interpretation = "overconfident — scaling DOWN probabilities" if T > 1.0 \
                     else "underconfident — scaling UP probabilities"
    print(f"  Model was {interpretation}")

    #scaled probs 
    probs_scaled  = torch.softmax(logits / T, dim=1).numpy()
    f1_scaled_arg = f1_score(labels, np.argmax(probs_scaled, axis=1),
                             average="macro", zero_division=0)
    print(f"Argmax Macro F1 after temperature scaling:  {f1_scaled_arg:.4f}")
    print(f" Change from baseline: {f1_scaled_arg - f1_base:+.4f}")

    # re-optimize thresholds on scaled probs
    opt_thresholds = find_optimal_thresholds(probs_scaled, labels)
    thresh_preds   = apply_thresholds(probs_scaled, opt_thresholds)
    f1_thresh      = f1_score(labels, thresh_preds, average="macro", zero_division=0)
    print(f"\nMacro F1 (temperature + re-optimised thresholds): {f1_thresh:.4f}")
    print(f"Change from original threshold F1: {f1_thresh - 0.43:+.4f}")

    print("\nFULL CLASSIFICATION REPORT (temp scaling + optimal thresholds)")
    print(classification_report(labels, thresh_preds,
                                target_names=DISEASE_NAMES, zero_division=0))

    # plots 
    ts = datetime.now().strftime("%m_%d_%H_%M")
    plot_calibration_comparison(probs_base, probs_scaled, labels, T, ts)

    #summary for report 

    print(f"Temperature T = {T:.4f}")
    print(f"Macro F1 baseline (argmax, no temp): {f1_base:.4f}")
    print(f"Macro F1 after temp (argmax):        {f1_scaled_arg:.4f}")
    print(f"Macro F1 after temp + thresholds:    {f1_thresh:.4f}")
    thresh_rounded = {k: round(float(v), 2) for k, v in opt_thresholds.items()}
    print(f"New thresholds: {thresh_rounded}")


if __name__ == "__main__":
    main()
