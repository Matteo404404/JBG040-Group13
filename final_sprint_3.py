import torch
import torch.nn as nn
import torch.optim as optim
import torch.nn.functional as F
from torch.optim.lr_scheduler import CosineAnnealingLR
from sklearn.metrics import f1_score, confusion_matrix, precision_recall_curve, recall_score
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

DISEASE_NAMES =["Atelectasis", "Effusion", "Infiltration", "No Finding", "Nodule", "Pneumothorax"]
CLINICAL_BETAS = {0: 1.0, 1: 1.0, 2: 1.5, 3: 1.0, 4: 0.5, 5: 2.0}

HARM_MATRIX = np.array([[0, 1, 1, 3, 1, 1],[1, 0, 1, 3, 1, 1],[1, 1, 0, 4, 1, 1],[1, 2, 2, 0, 2, 2],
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
    all_probs, all_true = [],[]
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


# Plotting functions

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

def plot_softmax_distributions(probs, y_true, ts, out_dir):
    fig, axes = plt.subplots(2, 3, figsize=(15, 9))
    for i, (name, ax) in enumerate(zip(DISEASE_NAMES, axes.flatten())):
        pos_mask = y_true == i
        neg_mask = ~pos_mask
        ax.hist(probs[neg_mask, i], bins=50, alpha=0.6, label="True Neg", color="#3498db", density=True)
        ax.hist(probs[pos_mask, i], bins=50, alpha=0.6, label="True Pos", color="#e74c3c", density=True)
        ax.set_title(name)
        ax.set_xlabel("Softmax probability")
        ax.set_ylabel("Density")
        ax.legend(fontsize=8)
    plt.tight_layout()
    plt.savefig(f"{out_dir}/s3_softmax_dist_{ts}.png", dpi=150)
    plt.close()

def plot_pr_curves(probs, y_true, thresholds, ts, out_dir):
    fig, axes = plt.subplots(2, 3, figsize=(15, 9))
    for i, (name, ax) in enumerate(zip(DISEASE_NAMES, axes.flatten())):
        y_bin = (y_true == i).astype(int)
        prec, rec, _ = precision_recall_curve(y_bin, probs[:, i])
        ax.plot(rec, prec, linewidth=1.5)
        ax.axvline(x=0.7, color="r", linestyle="--", alpha=0.4, label="Target recall")
        title = f"{name} (t={thresholds[i]:.2f})" if i in thresholds else name
        ax.set_title(title)
        ax.set_xlabel("Recall")
        ax.set_ylabel("Precision")
        ax.legend(fontsize=8)
        ax.grid(alpha=0.2)
    plt.tight_layout()
    plt.savefig(f"{out_dir}/s3_pr_curves_{ts}.png", dpi=150)
    plt.close()

def plot_calibration(probs, y_true, ts, out_dir):
    fig, axes = plt.subplots(2, 3, figsize=(15, 9))
    for i, (name, ax) in enumerate(zip(DISEASE_NAMES, axes.flatten())):
        y_bin = (y_true == i).astype(int)
        frac_pos, mean_pred = calibration_curve(y_bin, probs[:, i], n_bins=10)
        ax.plot([0, 1],[0, 1], "k--", label="Perfect")
        ax.plot(mean_pred, frac_pos, "b-o", label="Model", markersize=4)
        ax.set_title(name)
        ax.set_xlabel("Mean predicted prob")
        ax.set_ylabel("Fraction of positives")
        ax.legend(fontsize=8)
        ax.grid(alpha=0.2)
    plt.tight_layout()
    plt.savefig(f"{out_dir}/s3_calibration_{ts}.png", dpi=150)
    plt.close()

def plot_beta_sensitivity(probs, y_true, ts, out_dir):
    critical = {4: "Nodule", 5: "Pneumothorax"}
    beta_range =[0.25, 0.5, 0.75, 1.0, 1.5, 2.0, 3.0]
    fig, axes = plt.subplots(1, 2, figsize=(13, 5))
    for ax, (idx, name) in zip(axes, critical.items()):
        y_bin = (y_true == idx).astype(int)
        prec, rec, thresh_vals = precision_recall_curve(y_bin, probs[:, idx])
        opt_t, opt_f = [],[]
        for beta in beta_range:
            num = (1 + beta**2) * (prec[:-1] * rec[:-1])
            den = (beta**2 * prec[:-1]) + rec[:-1]
            f = np.divide(num, den, out=np.zeros_like(num), where=den != 0)
            best = np.argmax(f)
            opt_t.append(thresh_vals[best])
            opt_f.append(f[best])
        ax2 = ax.twinx()
        ax.plot(beta_range, opt_t, "b-o", label="Threshold")
        ax2.plot(beta_range, opt_f, "r--s", label="F-beta score")
        ax.set_xlabel("Beta")
        ax.set_ylabel("Threshold", color="b")
        ax2.set_ylabel("F-beta", color="r")
        ax.set_title(f"{name}: Beta Sensitivity")
        ax.legend(loc="upper left", fontsize=8)
        ax2.legend(loc="upper right", fontsize=8)
        ax.grid(alpha=0.2)
    plt.tight_layout()
    plt.savefig(f"{out_dir}/s3_beta_sensitivity_{ts}.png", dpi=150)
    plt.close()

def grad_cam(model, input_tensor, target_class, device):
    model.eval()
    input_tensor = input_tensor.unsqueeze(0).to(device)
    activations, gradients = {}, {}

    def fwd_hook(module, inp, out): activations["feat"] = out
    def bwd_hook(module, grad_in, grad_out): gradients["feat"] = grad_out[0]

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
    if cam.max() > 0: cam = cam / cam.max()
    return cam

def generate_gradcam_gallery(model, test_dataset, device, ts, out_dir, n_per_class=2):
    model.eval()
    fig, axes = plt.subplots(6, n_per_class * 2, figsize=(4 * n_per_class * 2, 22))
    for cls_idx in range(6):
        idxs = np.where(test_dataset.targets == cls_idx)[0]
        np.random.shuffle(idxs)
        found, col = 0, 0
        for sample_idx in idxs:
            if found >= n_per_class: break
            img, label = test_dataset[sample_idx]
            with torch.no_grad():
                pred = model(img.unsqueeze(0).to(device)).argmax(1).item()
            if pred != label: continue

            cam = grad_cam(model, img, cls_idx, device)
            img_np = img.squeeze().numpy()

            axes[cls_idx, col].imshow(img_np, cmap="bone")
            axes[cls_idx, col].set_title(f"{DISEASE_NAMES[cls_idx]}", fontsize=9)
            axes[cls_idx, col].axis("off")

            axes[cls_idx, col + 1].imshow(img_np, cmap="bone")
            axes[cls_idx, col + 1].imshow(cam, cmap="jet", alpha=0.4)
            axes[cls_idx, col + 1].set_title("Grad-CAM", fontsize=9)
            axes[cls_idx, col + 1].axis("off")

            col += 2
            found += 1
        while col < n_per_class * 2:
            axes[cls_idx, col].axis("off")
            col += 1
    plt.tight_layout()
    plt.savefig(f"{out_dir}/s3_gradcam_gallery_{ts}.png", dpi=150, bbox_inches="tight")
    plt.close()


# Experiment runners

def run_cascade_experiment(config):
    set_seed(config["seed"])
    print(f"\nStarting Experiment {config['name']} (Hierarchical Cascade)")
    device = "cuda" if torch.cuda.is_available() else "cpu"

    p_tr, p_te = Path("dc1/data/X_train.npy"), Path("dc1/data/X_test.npy")
    l_tr, l_te = Path("dc1/data/Y_train.npy"), Path("dc1/data/Y_test.npy")

    print("\nTraining Screener (Healthy vs Diseased)")
    ds_bin_tr = ImageDataset(p_tr, l_tr, augment=True, enhanced_aug=True, mode="binary")
    ds_bin_te = ImageDataset(p_te, l_te, augment=False, mode="binary")

    model_bin = Net(n_classes=2).to(device)
    w = compute_class_weights(ds_bin_tr.targets, 2, device)
    loss_fn = nn.CrossEntropyLoss(weight=w)
    opt = optim.AdamW(model_bin.parameters(), lr=0.001, weight_decay=1e-3)
    early_stop = EarlyStopping(patience=10)

    for e in range(config["nb_epochs"]):
        train_model(model_bin, BatchSampler(32, ds_bin_tr), opt, loss_fn, device)
        v_loss, true, pred = test_model(model_bin, BatchSampler(100, ds_bin_te), loss_fn, device)
        avg_v = sum(v_loss) / len(v_loss)
        print(f"Epoch {e + 1} | Val Loss: {avg_v:.4f}")
        early_stop(-avg_v.item(), model_bin)
        if early_stop.early_stop: break
    early_stop.restore(model_bin)

    probs_bin, _ = tta_predict(model_bin, BatchSampler(100, ds_bin_te), device)
    screener_t = 0.3  # default fallback or optimized

    print("\nTraining Specialist (5 disease classes)")
    ds_sp_tr = ImageDataset(p_tr, l_tr, augment=True, enhanced_aug=True, mode="specialist")
    ds_sp_te = ImageDataset(p_te, l_te, augment=False, mode="specialist")

    model_sp = Net(n_classes=5).to(device)
    w_sp = compute_class_weights(ds_sp_tr.targets, 5, device)
    loss_fn_sp = nn.CrossEntropyLoss(weight=w_sp)
    opt_sp = optim.AdamW(model_sp.parameters(), lr=0.001, weight_decay=1e-3)
    early_sp = EarlyStopping(patience=10)

    for e in range(config["nb_epochs"]):
        train_model(model_sp, BatchSampler(32, ds_sp_tr), opt_sp, loss_fn_sp, device)
        v_loss, _, _ = test_model(model_sp, BatchSampler(100, ds_sp_te), loss_fn_sp, device)
        avg_v = sum(v_loss) / len(v_loss)
        print(f"Epoch {e + 1} | Val Loss: {avg_v:.4f}")
        early_sp(-avg_v.item(), model_sp)
        if early_sp.early_stop: break
    early_sp.restore(model_sp)

    print("\nFinal Cascade Evaluation")
    ds_all_te = ImageDataset(p_te, l_te, augment=False)
    samp = BatchSampler(100, ds_all_te)
    model_bin.eval()
    model_sp.eval()

    final_preds, y_true = [],[]
    with torch.no_grad():
        for x, y in samp:
            x = x.to(device)
            p_bin = torch.softmax(model_bin(x), 1)[:, 1].cpu().numpy()
            p_sp = torch.softmax(model_sp(x), 1).cpu().numpy()

            for i in range(len(y)):
                if p_bin[i] < screener_t:
                    final_preds.append(3)  # No Finding
                else:
                    mapped = [0, 1, 2, 4, 5]
                    final_preds.append(mapped[np.argmax(p_sp[i])])
            y_true.extend(y.tolist())

    f1 = f1_score(y_true, final_preds, average="macro")
    print(f"Cascade Macro F1: {f1:.4f}")
    return {"name": config["name"], "f1": f1, "y_true": y_true, "y_pred": final_preds, "model_bin": model_bin, "model_sp": model_sp}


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

    thresh_preds =[]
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
        "thresh_preds": thresh_preds,
        "train_losses": train_losses,
        "val_losses": val_losses,
        "f1_scores": f1_scores,
        "probs_tta": probs,
        "thresholds": thresholds,
        "test_dataset": ds_te
    }


def main(args):
    out_dir = "artifacts"
    os.makedirs(out_dir, exist_ok=True)
    os.makedirs("model_weights", exist_ok=True)
    ts = datetime.now().strftime("%m_%d_%H_%M")
    device = "cuda" if torch.cuda.is_available() else "cpu"

    configs = {
        "D": {"name": "D", "use_residual": False, "enhanced_aug": True, "nb_epochs": args.nb_epochs, "seed": 42},
        "E": {"name": "E", "use_residual": True, "enhanced_aug": True, "nb_epochs": args.nb_epochs, "seed": 42},
        "J": {"name": "J", "nb_epochs": args.nb_epochs, "seed": 42}
    }

    for key in args.experiments.split(","):
        key = key.strip()
        if key not in configs:
            continue

        if key == "J":
            res = run_cascade_experiment(configs[key])
            torch.save(res["model_bin"].state_dict(), f"model_weights/sprint3_{key}_screener_{ts}.pth")
            torch.save(res["model_sp"].state_dict(), f"model_weights/sprint3_{key}_specialist_{ts}.pth")
            plot_confusion(res["y_true"], res["y_pred"], f"Exp {key}: Confusion (Cascade)", f"s3_cm_thresh_{key}_{ts}.png", "Blues", out_dir)
            plot_clinical_harm(res["y_true"], res["y_pred"], f"{key}_{ts}", out_dir)
        else:
            res = run_standard_experiment(configs[key])
            torch.save(res["model"].state_dict(), f"model_weights/sprint3_{key}_{ts}.pth")

            # Base plots
            plot_learning_curves(res["train_losses"], res["val_losses"], res["f1_scores"], f"{key}_{ts}", out_dir)
            plot_confusion(res["y_true"], res["argmax_preds"], f"Exp {key}: Confusion (Argmax)", f"s3_cm_argmax_{key}_{ts}.png", "Oranges", out_dir)
            plot_confusion(res["y_true"], res["thresh_preds"], f"Exp {key}: Confusion (Threshold+TTA)", f"s3_cm_thresh_{key}_{ts}.png", "Blues", out_dir)

            # Full analysis plots
            print(f"Generating detailed artifacts for Exp {key}...")
            plot_clinical_harm(res["y_true"], res["thresh_preds"], f"{key}_{ts}", out_dir)
            plot_softmax_distributions(res["probs_tta"], res["y_true"], f"{key}_{ts}", out_dir)
            plot_pr_curves(res["probs_tta"], res["y_true"], res["thresholds"], f"{key}_{ts}", out_dir)
            plot_calibration(res["probs_tta"], res["y_true"], f"{key}_{ts}", out_dir)
            plot_beta_sensitivity(res["probs_tta"], res["y_true"], f"{key}_{ts}", out_dir)
            generate_gradcam_gallery(res["model"], res["test_dataset"], device, f"{key}_{ts}", out_dir)

    print("\nDone. All artifacts saved to 'artifacts/', models to 'model_weights/'.")

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--nb_epochs", default=40, type=int)
    parser.add_argument("--experiments", default="D,E,J", type=str)
    main(parser.parse_args())
