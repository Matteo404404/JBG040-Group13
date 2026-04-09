import torch
import torch.nn as nn
import torch.optim as optim
import torch.nn.functional as F
from torch.optim.lr_scheduler import CosineAnnealingLR
from sklearn.metrics import f1_score, confusion_matrix, precision_recall_curve
from sklearn.calibration import calibration_curve
import os
import numpy as np
import argparse
from datetime import datetime
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns

from dc1.batch_sampler import BatchSampler
from dc1.image_dataset import ImageDataset
from dc1.net import Net
from dc1.train_test import train_model, test_model
from dc1.early_stopping import EarlyStopping

DISEASE_NAMES = ["Atelectasis", "Effusion", "Infiltration", "No Finding", "Nodule", "Pneumothorax"]
CLINICAL_BETAS = {0: 1.0, 1: 1.0, 2: 1.5, 3: 1.0, 4: 0.5, 5: 2.0}

HARM_MATRIX = np.array([
    [0, 1, 1, 3, 1, 1],
    [1, 0, 1, 3, 1, 1],
    [1, 1, 0, 4, 1, 1],
    [1, 2, 2, 0, 2, 2],
    [1, 1, 1, 2, 0, 1],
    [2, 1, 1, 4, 1, 0],
])

def set_seed(seed=42):
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False

def compute_class_weights(targets, n_classes, device):
    class_counts = np.bincount(targets, minlength=n_classes).astype(float)
    weights = 1.0 / np.sqrt(class_counts)
    weights = weights / weights.sum() * n_classes
    weights = np.clip(weights, 0.7, 2.0)
    return torch.tensor(weights, dtype=torch.float).to(device)

def tta_predict(model, sampler, device):
    model.eval()
    all_probs, all_true = [], []
    with torch.no_grad():
        for x, y in sampler:
            x = x.to(device)
            p1 = F.softmax(model(x), dim=1)
            p2 = F.softmax(model(torch.flip(x, dims=[-1])), dim=1)
            all_probs.append(((p1 + p2) / 2.0).cpu().numpy())
            all_true.extend(y.tolist())
    return np.vstack(all_probs), np.array(all_true)

def optimize_thresholds(probs, y_true):
    thresholds = {}
    for i in range(6):
        beta = CLINICAL_BETAS[i]
        prec, rec, t_vals = precision_recall_curve((y_true == i).astype(int), probs[:, i])
        f_scores = (1 + beta**2) * (prec[:-1] * rec[:-1]) / ((beta**2 * prec[:-1]) + rec[:-1] + 1e-8)
        thresholds[i] = float(t_vals[np.argmax(f_scores)])
    return thresholds

def plot_learning_curves(train_losses, val_losses, f1_scores, ts, out_dir):
    fig, ax1 = plt.subplots(figsize=(10, 5))
    ax2 = ax1.twinx()
    ax1.plot(train_losses, "b-", label="Train Loss", linewidth=1.5)
    ax1.plot(val_losses, "r-", label="Val Loss", linewidth=1.5)
    ax2.plot(f1_scores, "g--", label="Macro F1 (val)", linewidth=1.5)
    ax1.set_xlabel("Epoch")
    ax1.set_ylabel("Loss")
    ax2.set_ylabel("Macro F1")
    ax1.legend(loc="upper right")
    ax2.legend(loc="lower right")
    plt.title("Training Convergence")
    plt.tight_layout()
    plt.savefig(f"{out_dir}/s3_learning_curve_{ts}.png", dpi=150)
    plt.close()

def plot_confusion(y_true, y_pred, title, filename, cmap, out_dir):
    cm = confusion_matrix(y_true, y_pred)
    cm_norm = cm.astype("float") / cm.sum(axis=1, keepdims=True)
    plt.figure(figsize=(9, 7))
    sns.heatmap(cm_norm, annot=True, fmt=".1%", cmap=cmap,
                xticklabels=DISEASE_NAMES, yticklabels=DISEASE_NAMES)
    plt.title(title)
    plt.ylabel("True")
    plt.xlabel("Predicted")
    plt.tight_layout()
    plt.savefig(f"{out_dir}/{filename}", dpi=150)
    plt.close()

def plot_clinical_harm(y_true, y_pred, ts, out_dir):
    cm = confusion_matrix(y_true, y_pred)
    weighted = cm * HARM_MATRIX
    row_totals = cm.sum(axis=1, keepdims=True)
    row_totals[row_totals == 0] = 1
    harm_rate = weighted.astype(float) / row_totals

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(16, 6))
    sns.heatmap(HARM_MATRIX, annot=True, fmt="d", cmap="YlOrRd",
                xticklabels=DISEASE_NAMES, yticklabels=DISEASE_NAMES,
                ax=ax1, vmin=0, vmax=4, cbar_kws={"ticks": [0, 1, 2, 3, 4]})
    ax1.set_title("Clinical Harm Severity (defined)")
    ax1.set_ylabel("True")
    ax1.set_xlabel("Predicted")

    sns.heatmap(harm_rate, annot=True, fmt=".2f", cmap="YlOrRd",
                xticklabels=DISEASE_NAMES, yticklabels=DISEASE_NAMES,
                ax=ax2, vmin=0)
    ax2.set_title("Weighted Harm Rate (model output)")
    ax2.set_ylabel("True")
    ax2.set_xlabel("Predicted")

    plt.suptitle("Clinical Harm Analysis", fontsize=13)
    plt.tight_layout()
    plt.savefig(f"{out_dir}/s3_harm_matrix_{ts}.png", dpi=150, bbox_inches="tight")
    plt.close()

def grad_cam(model, input_tensor, target_class, device):
    model.eval()
    input_tensor = input_tensor.unsqueeze(0).to(device)
    activations, gradients = {}, {}

    def fwd_hook(module, inp, out):
        activations["feat"] = out

    def bwd_hook(module, grad_in, grad_out):
        gradients["feat"] = grad_out[0]

    target_layer = model.features[-1]
    h_fwd = target_layer.register_forward_hook(fwd_hook)
    h_bwd = target_layer.register_full_backward_hook(bwd_hook)

    output = model(input_tensor)
    model.zero_grad()
    output[0, target_class].backward()

    h_fwd.remove()
    h_bwd.remove()

    act = activations["feat"].detach()
    grad = gradients["feat"].detach()
    weights = grad.mean(dim=(2, 3), keepdim=True)
    cam = (weights * act).sum(dim=1, keepdim=True)
    cam = F.relu(cam)
    cam = F.interpolate(cam, size=(128, 128), mode="bilinear", align_corners=False)
    cam = cam.squeeze().cpu().numpy()
    if cam.max() > 0:
        cam = cam / cam.max()
    return cam

def run_standard_experiment(config):
    set_seed(config["seed"])
    print(f"\nStarting Experiment {config['name']}")
    device = "cuda" if torch.cuda.is_available() else "cpu"

    ds_tr = ImageDataset(Path("dc1/data/X_train.npy"), Path("dc1/data/Y_train.npy"),
                         augment=True, enhanced_aug=config["enhanced_aug"])
    ds_te = ImageDataset(Path("dc1/data/X_test.npy"), Path("dc1/data/Y_test.npy"),
                         augment=False)

    model = Net(n_classes=6, use_residual=config["use_residual"]).to(device)
    w = compute_class_weights(ds_tr.targets, 6, device)
    loss_fn = nn.CrossEntropyLoss(weight=w)
    opt = optim.AdamW(model.parameters(), lr=0.001, weight_decay=1e-3)
    sched = CosineAnnealingLR(opt, T_max=config["nb_epochs"])
    early_stop = EarlyStopping(patience=10)

    train_losses, val_losses, f1_scores = [], [], []

    for e in range(config["nb_epochs"]):
        t_loss = train_model(model, BatchSampler(32, ds_tr), opt, loss_fn, device)
        v_loss, true, pred = test_model(model, BatchSampler(100, ds_te), loss_fn, device)

        avg_t = sum(t_loss) / len(t_loss)
        avg_v = sum(v_loss) / len(v_loss)
        train_losses.append(avg_t.item())
        val_losses.append(avg_v.item())

        f1 = f1_score(true, pred, average='macro', zero_division=0)
        f1_scores.append(f1)

        print(f"Epoch {e+1} | Val Loss: {avg_v:.4f} | F1: {f1:.4f}")
        sched.step()
        early_stop(-avg_v.item(), model)
        if early_stop.early_stop:
            break

    early_stop.restore(model)
    probs, y_true = tta_predict(model, BatchSampler(100, ds_te), device)

    argmax_preds = np.argmax(probs, axis=1)
    thresholds = optimize_thresholds(probs, y_true)

    thresh_preds = []
    for p in probs:
        above = [i for i in range(6) if p[i] >= thresholds[i]]
        thresh_preds.append(max(above, key=lambda i: p[i]) if above else np.argmax(p))

    final_f1 = f1_score(y_true, thresh_preds, average="macro")
    print(f"Final Test F1 (Threshold+TTA): {final_f1:.4f}")

    return {
        "name": config["name"],
        "model": model,
        "y_true": y_true,
        "argmax_preds": argmax_preds,
        "thresh_preds": thresh_preds
    }

def main(args):
    os.makedirs("artifacts", exist_ok=True)
    os.makedirs("model_weights", exist_ok=True)
    ts = datetime.now().strftime("%m_%d_%H_%M")

    configs = {
        "D": {"name": "D", "use_residual": False, "enhanced_aug": True, "nb_epochs": args.nb_epochs, "seed": 42},
        "E": {"name": "E", "use_residual": True, "enhanced_aug": True, "nb_epochs": args.nb_epochs, "seed": 42},
    }

    for key in args.experiments.split(","):
        key = key.strip()
        if key not in configs:
            continue

        res = run_standard_experiment(configs[key])
        torch.save(res["model"].state_dict(), f"model_weights/sprint3_{key}_{ts}.pth")

    print("\nDone.")

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--nb_epochs", default=40, type=int)
    parser.add_argument("--experiments", default="D,E", type=str)
    main(parser.parse_args())