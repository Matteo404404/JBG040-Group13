import torch
import torch.nn.functional as F
import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path
from datetime import datetime
from sklearn.metrics import precision_recall_curve, precision_score, recall_score
from sklearn.calibration import calibration_curve

from dc1.image_dataset import ImageDataset
from dc1.batch_sampler import BatchSampler
from dc1.net import Net

DISEASE_NAMES = ["Atelectasis", "Effusion", "Infiltration",
                 "No Finding", "Nodule", "Pneumothorax"]

CLINICAL_PROFILES = {
    0: {"name": "Atelectasis",   "beta": 1.0},
    1: {"name": "Effusion",      "beta": 1.0},
    2: {"name": "Infiltration",  "beta": 1.5},
    3: {"name": "No Finding",    "beta": 1.0},
    4: {"name": "Nodule",        "beta": 0.5},
    5: {"name": "Pneumothorax",  "beta": 2.0},
}

FN_RISK = {0: "Moderate", 1: "Moderate", 2: "High",
           3: "Low", 4: "Low-Med", 5: "Critical"}
FP_RISK = {0: "Moderate", 1: "Moderate", 2: "Low",
           3: "Moderate", 4: "High", 5: "Moderate"}


def get_scores(model_path, data_x, data_y, use_tta=False, use_residual=False):
    """
    Load model, run inference on given data.
    If use_tta, averages softmax of original + horizontal flip.
    """
    device = ("cuda" if torch.cuda.is_available()
              else "mps" if torch.backends.mps.is_available()
              else "cpu")
    model = Net(n_classes=6, use_residual=use_residual)
    model.load_state_dict(torch.load(model_path, map_location=device, weights_only=True))
    model.to(device)
    model.eval()

    dataset = ImageDataset(Path(data_x), Path(data_y), augment=False)
    sampler = BatchSampler(batch_size=100, dataset=dataset, balanced=False)

    y_scores_all, y_true_all = [], []
    with torch.no_grad():
        for x, y in sampler:
            x = x.to(device)
            if use_tta:
                probs_orig = F.softmax(model(x), dim=1)
                probs_flip = F.softmax(model(torch.flip(x, dims=[-1])), dim=1)
                probs = (probs_orig + probs_flip) / 2.0
            else:
                probs = F.softmax(model(x), dim=1)
            y_scores_all.append(probs.cpu().numpy())
            y_true_all.extend(y.tolist())

    return np.vstack(y_scores_all), np.array(y_true_all)


def optimize_thresholds(y_scores, y_true, ts):
    fig, axes = plt.subplots(2, 3, figsize=(18, 10))
    axes = axes.flatten()
    optimal_thresholds = {}

    print("\nOptimal Thresholds (F-beta derived):")
    for i in range(6):
        beta = CLINICAL_PROFILES[i]["beta"]
        y_true_bin = (y_true == i).astype(int)
        precision, recall, thresholds = precision_recall_curve(y_true_bin, y_scores[:, i])

        num = (1 + beta**2) * (precision[:-1] * recall[:-1])
        den = (beta**2 * precision[:-1]) + recall[:-1]
        f_scores = np.divide(num, den, out=np.zeros_like(num), where=den != 0)

        best_idx = np.argmax(f_scores)
        best_t = thresholds[best_idx]
        optimal_thresholds[i] = best_t

        ax = axes[i]
        ax.plot(recall[:-1], precision[:-1], lw=2, color="#2980b9")
        ax.axvline(x=recall[best_idx], color="#e74c3c", linestyle="--",
                   label=f"Threshold: {best_t:.2f}")
        ax.set_title(f"{DISEASE_NAMES[i]} (F{beta})")
        ax.set_xlabel("Recall")
        ax.set_ylabel("Precision")
        ax.legend()
        ax.grid(alpha=0.3)
        print(f"  {DISEASE_NAMES[i]:<15} beta={beta}: {best_t:.4f}")

    plt.suptitle("PR Curves & Optimal Clinical Thresholds", fontsize=14)
    plt.tight_layout()
    plt.savefig(f"artifacts/pr_curves_optimized_{ts}.png", dpi=150, bbox_inches="tight")
    plt.close()
    return optimal_thresholds


def beta_sensitivity_analysis(y_scores, y_true, ts):
    critical = {4: "Nodule", 5: "Pneumothorax"}
    beta_range = [0.25, 0.5, 0.75, 1.0, 1.5, 2.0, 3.0]
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))

    for ax, (idx, name) in zip(axes, critical.items()):
        y_true_bin = (y_true == idx).astype(int)
        precision, recall, thresholds = precision_recall_curve(y_true_bin, y_scores[:, idx])
        opt_thresh, opt_scores = [], []

        for beta in beta_range:
            num = (1 + beta**2) * (precision[:-1] * recall[:-1])
            den = (beta**2 * precision[:-1]) + recall[:-1]
            f = np.divide(num, den, out=np.zeros_like(num), where=den != 0)
            best = np.argmax(f)
            opt_thresh.append(thresholds[best])
            opt_scores.append(f[best])

        ax2 = ax.twinx()
        ax.plot(beta_range, opt_thresh, "b-o", label="Optimal threshold")
        ax2.plot(beta_range, opt_scores, "r--s", label="F-beta score")
        ax.set_xlabel("Beta")
        ax.set_ylabel("Optimal Threshold", color="b")
        ax2.set_ylabel("F-beta Score", color="r")
        ax.set_title(f"{name}: Sensitivity to Beta")
        ax.legend(loc="upper left")
        ax2.legend(loc="upper right")
        ax.grid(alpha=0.3)

    plt.suptitle("Beta Sensitivity Analysis", fontsize=13)
    plt.tight_layout()
    plt.savefig(f"artifacts/beta_sensitivity_{ts}.png", dpi=150)
    plt.close()
    print("Saved: beta_sensitivity")


def plot_calibration(y_scores, y_true, ts):
    fig, axes = plt.subplots(2, 3, figsize=(15, 10))
    axes = axes.flatten()

    for i, (name, ax) in enumerate(zip(DISEASE_NAMES, axes)):
        frac_pos, mean_pred = calibration_curve(
            (y_true == i).astype(int), y_scores[:, i], n_bins=10
        )
        ax.plot([0, 1], [0, 1], "k--", label="Perfect")
        ax.plot(mean_pred, frac_pos, "b-o", label="Model")
        ax.set_title(name)
        ax.set_xlabel("Mean Predicted Probability")
        ax.set_ylabel("Fraction of Positives")
        ax.legend()
        ax.grid(alpha=0.3)

    plt.suptitle("Calibration Curves (Reliability Diagrams)", fontsize=14)
    plt.tight_layout()
    plt.savefig(f"artifacts/calibration_curves_{ts}.png", dpi=150)
    plt.close()
    print("Saved: calibration_curves")


def print_decision_summary(optimal_thresholds, y_scores, y_true):
    print("\nClinical threshold decision summary:")
    print(f"{'Disease':<15} {'Beta':>5} {'Thresh':>8} {'Prec':>8} {'Rec':>8} {'FN risk':>10} {'FP risk':>10}")
    for i in range(6):
        t = optimal_thresholds[i]
        beta = CLINICAL_PROFILES[i]["beta"]
        y_true_bin = (y_true == i).astype(int)
        y_pred_bin = (y_scores[:, i] >= t).astype(int)
        prec = precision_score(y_true_bin, y_pred_bin, zero_division=0)
        rec = recall_score(y_true_bin, y_pred_bin, zero_division=0)
        print(f"{DISEASE_NAMES[i]:<15} {beta:>5} {t:>8.2f} "
              f"{prec:>7.1%} {rec:>7.1%} "
              f"{FN_RISK[i]:>10} {FP_RISK[i]:>10}")

    print("\nCopy into code:")
    print("CLINICAL_THRESHOLDS =",
          {k: round(float(v), 2) for k, v in optimal_thresholds.items()})


if _name_ == "_main_":
    import argparse
    import os

    parser = argparse.ArgumentParser()
    parser.add_argument("--model", required=True, help="Path to .pth weights file")
    parser.add_argument("--residual", action="store_true", help="Model uses residual blocks")
    parser.add_argument("--tta", action="store_true", help="Use test-time augmentation")
    # Sprint 3: optimize thresholds on val set, evaluate on test set
    parser.add_argument("--val_x", default=None, help="Path to val X .npy (if omitted, uses test set)")
    parser.add_argument("--val_y", default=None, help="Path to val Y .npy")
    args = parser.parse_args()

    os.makedirs("artifacts", exist_ok=True)
    ts = datetime.now().strftime("%m_%d_%H_%M")

    # decide which data to optimize thresholds on
    if args.val_x and args.val_y:
        print("Optimizing thresholds on VALIDATION set (Sprint 3)")
        opt_x, opt_y = args.val_x, args.val_y
    else:
        print("Optimizing thresholds on TEST set (Sprint 2 style)")
        opt_x, opt_y = "dc1/data/X_test.npy", "dc1/data/Y_test.npy"

    print(f"Loading model: {args.model}")
    y_scores, y_true = get_scores(args.model, opt_x, opt_y,
                                   use_tta=args.tta, use_residual=args.residual)

    optimal_thresholds = optimize_thresholds(y_scores, y_true, ts)
    beta_sensitivity_analysis(y_scores, y_true, ts)
    plot_calibration(y_scores, y_true, ts)
    print_decision_summary(optimal_thresholds, y_scores, y_true)

    # if we optimized on val, also show test performance
    if args.val_x and args.val_y:
        print("\nEvaluating on TEST set with val-derived thresholds:")
        y_scores_test, y_true_test = get_scores(
            args.model, "dc1/data/X_test.npy", "dc1/data/Y_test.npy",
            use_tta=args.tta, use_residual=args.residual,
        )
        print_decision_summary(optimal_thresholds, y_scores_test, y_true_test)