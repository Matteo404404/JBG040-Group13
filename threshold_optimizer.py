import torch
import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path
from datetime import datetime
from sklearn.metrics import precision_recall_curve, precision_score, recall_score, roc_curve, confusion_matrix, confusion_matrix_at_thresholds
from sklearn.calibration import calibration_curve

from dc1.image_dataset import ImageDataset
from dc1.batch_sampler import BatchSampler
from dc1.net import Net

DISEASE_NAMES = ["Atelectasis", "Effusion", "Infiltration", 
                 "No Finding", "Nodule", "Pneumothorax"]

THRESHOLD_METHODS =["beta", "sendist", "sencp", "MCC"]

CLINICAL_PROFILES = {
    0: {"name": "Atelectasis",   "beta": 1.0, "sendist":1.0, "sencp":0.5, "MCC":np.nan},
    1: {"name": "Effusion",      "beta": 1.0, "sendist":1.0, "sencp":0.5, "MCC":np.nan},
    2: {"name": "Infiltration",  "beta": 1.5, "sendist":1.5, "sencp":0.75, "MCC":np.nan},
    3: {"name": "No Finding",    "beta": 1.0, "sendist":1.0, "sencp":0.5, "MCC":np.nan},
    4: {"name": "Nodule",        "beta": 0.5, "sendist":0.5, "sencp":0.25, "MCC":np.nan},
    5: {"name": "Pneumothorax",  "beta": 2.0, "sendist":2.0, "sencp":1, "MCC":np.nan},
}

FN_RISK = {0:"Moderate", 1:"Moderate", 2:"High", 
           3:"Low", 4:"Low-Med", 5:"Critical"}
FP_RISK = {0:"Moderate", 1:"Moderate", 2:"Low", 
           3:"Moderate", 4:"High", 5:"Moderate"}


def get_scores(model_path):
    device = ("cuda" if torch.cuda.is_available() 
              else "mps" if torch.backends.mps.is_available() 
              else "cpu")
    model = Net(n_classes=6)
    model.load_state_dict(torch.load(model_path, map_location=device))
    model.to(device)
    model.eval()

    test_dataset = ImageDataset(
        Path("dc1/data/X_test.npy"), Path("dc1/data/Y_test.npy"), augment=False
    )
    test_sampler = BatchSampler(batch_size=100, dataset=test_dataset, balanced=False)

    y_scores_all, y_true_all = [], []
    with torch.no_grad():
        for x, y in test_sampler:
            scores = torch.softmax(model(x.to(device)), dim=1)
            y_scores_all.append(scores.cpu().numpy())
            y_true_all.extend(y.tolist())

    return np.vstack(y_scores_all), np.array(y_true_all)


def beta_method(y_true_bin, y_score, beta):
    precision, recall, thresholds = precision_recall_curve(y_true_bin, y_score)
    num = (1 + beta ** 2) * (precision[:-1] * recall[:-1])
    den = (beta ** 2 * precision[:-1]) + recall[:-1]
    f_scores = np.divide(num, den, out=np.zeros_like(num), where=den != 0)

    return recall[:-1], precision[:-1], thresholds, f_scores


def sendist_method(y_true_bin, y_score, c):
    fpr, recall, thresholds = roc_curve(y_true_bin, y_score)
    sendist = np.sqrt((1 + c - recall[:-1]) ** 2 + fpr[:-1] ** 2)

    return fpr[:-1], recall[:-1], thresholds, sendist


def sencp_method(y_true_bin, y_score, c):
    fpr, recall, thresholds = roc_curve(y_true_bin, y_score)
    sencp = recall[:-1] * (1 - fpr[:-1] + c)

    return fpr[:-1], recall[:-1], thresholds, sencp


def mcc_method(y_true_bin, y_score):
    tns, fps, fns, tps, thresholds = confusion_matrix_at_thresholds(y_true_bin, y_score)
    num = tps[:-1] * tns[:-1] - fps[:-1] * fns[:-1]
    den = np.sqrt((tps[:-1] + fps[:-1]) * (tps[:-1] + fns[:-1]) * (tns[:-1] + fps[:-1]) * (tns[:-1] + fns[:-1]))
    mcc = np.divide(num, den, out=np.zeros_like(num), where=den != 0)

    recall = tps[:-1] / (tps[:-1] + fns[:-1])
    precision = tps[:-1] / (tps[:-1] + fps[:-1])
    return recall[:-1], precision[:-1], thresholds, mcc


def optimize_thresholds(y_scores, y_true, ts, method):
    fig, axes = plt.subplots(2, 3, figsize=(18, 10))
    axes = axes.flatten()
    optimal_thresholds = {}

    x_labels = {"beta": "recall", "sendist": "fpr", "sencp": "fpr", "MCC": "recall"}
    y_labels = {"beta": "precision", "sendist": "recall", "sencp": "recall", "MCC": "precision"}

    print(f"\nOptimal Thresholds ({method} derived):")
    for i in range(6):
        config_param = CLINICAL_PROFILES[i][method]
        y_true_bin = (y_true == i).astype(int)

        if method =='beta':
            x_axis,  y_axis, thresholds, f_score = beta_method(y_true_bin, y_scores[:, i], config_param)
            best_idx = np.argmax(f_score)

        elif method == 'sendist':
            x_axis,  y_axis, thresholds, sendist = sendist_method(y_true_bin, y_scores[:, i], config_param)
            best_idx = np.argmin(sendist)

        elif method=='sencp':
            x_axis, y_axis, thresholds, sencp = sencp_method(y_true_bin, y_scores[:, i], config_param)
            best_idx = np.argmax(sencp)

        elif method == "MCC":
            x_axis,  y_axis, thresholds, mcc = mcc_method(y_true_bin, y_scores[:, i])
            best_idx = np.argmax(mcc)

        else:
            raise ValueError(f"Unknown method {method}")

        best_t = thresholds[best_idx]
        optimal_thresholds[i] = best_t

        ax = axes[i]
        ax.plot(x_axis, y_axis, lw=2, color='#2980b9')
        ax.axvline(x=x_axis[best_idx], color='#e74c3c', linestyle='--',
                   label=f'Threshold: {best_t:.2f}')
        ax.set_title(f"{DISEASE_NAMES[i]} ({method}:{config_param})")
        ax.set_xlabel(x_labels[method])
        ax.set_ylabel(y_labels[method])
        ax.legend()
        ax.grid(alpha=0.3)
        print(f"  {DISEASE_NAMES[i]:<15} param={config_param}: {best_t:.4f}")

    plt.suptitle(f"PR Curves & Optimal Clinical Thresholds {method}", fontsize=14)
    plt.tight_layout()
    plt.savefig(f"artifacts/pr_curves_optimized_{method}_{ts}.png", dpi=150, bbox_inches='tight')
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
            f = np.divide(num, den, out=np.zeros_like(num), where=den!=0)
            best = np.argmax(f)
            opt_thresh.append(thresholds[best])
            opt_scores.append(f[best])

        ax2 = ax.twinx()
        ax.plot(beta_range, opt_thresh, 'b-o', label='Optimal threshold')
        ax2.plot(beta_range, opt_scores, 'r--s', label='F-beta score')
        ax.set_xlabel('Beta')
        ax.set_ylabel('Optimal Threshold', color='b')
        ax2.set_ylabel('F-beta Score', color='r')
        ax.set_title(f'{name}: Sensitivity to Beta')
        ax.legend(loc='upper left')
        ax2.legend(loc='upper right')
        ax.grid(alpha=0.3)

    plt.suptitle('Beta Sensitivity Analysis', fontsize=13)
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
        ax.plot([0, 1], [0, 1], 'k--', label='Perfect')
        ax.plot(mean_pred, frac_pos, 'b-o', label='Model')
        ax.set_title(name)
        ax.set_xlabel('Mean Predicted Probability')
        ax.set_ylabel('Fraction of Positives')
        ax.legend()
        ax.grid(alpha=0.3)

    plt.suptitle('Calibration Curves (Reliability Diagrams)', fontsize=14)
    plt.tight_layout()
    plt.savefig(f"artifacts/calibration_curves_{ts}.png", dpi=150)
    plt.close()
    print("Saved: calibration_curves")


def print_decision_summary(optimal_thresholds, y_scores, y_true, method):
    print("CLINICAL THRESHOLD DECISION SUMMARY - METHOD:", method)

    for i in range(6):
        t = optimal_thresholds[i]
        optimize_param = CLINICAL_PROFILES[i][method]
        y_true_bin = (y_true == i).astype(int)
        y_pred_bin = (y_scores[:, i] >= t).astype(int)

        prec = precision_score(y_true_bin, y_pred_bin, zero_division=0)
        rec = recall_score(y_true_bin, y_pred_bin, zero_division=0)
        tn,fp,_,_ = confusion_matrix(y_true_bin, y_pred_bin).ravel().tolist()
        fpr = fp / (fp + tn)

        print(f"{DISEASE_NAMES[i]:<15} {optimize_param:>5} {t:>10.2f} "
              f"{prec:>10.1%} {rec:>8.1%}, {fpr:>8.1%} "
              f"{FN_RISK[i]:>10} {FP_RISK[i]:>10}")
    print("\nCopy into main.py:")
    print(method, "CLINICAL_THRESHOLDS =",
          {k: round(float(v), 2) for k, v in optimal_thresholds.items()})


if __name__ == '__main__': # here put last weights, this one is the one we used to put the thresholds for the realsed model
    MODEL_PATH = "model_weights/sprint2_03_15_14_19.pth"
    ts = datetime.now().strftime("%m_%d_%H_%M")

    print("Loading model and running inference...")
    y_scores, y_true = get_scores(MODEL_PATH)

    for method in THRESHOLD_METHODS:
        optimal_thresholds = optimize_thresholds(y_scores, y_true, ts, method)
        print_decision_summary(optimal_thresholds, y_scores, y_true, method)

    beta_sensitivity_analysis(y_scores, y_true, ts)
    plot_calibration(y_scores, y_true, ts)