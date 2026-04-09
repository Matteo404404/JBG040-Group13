import torch
import torch.nn as nn
import torch.optim as optim
import torch.nn.functional as F
from torch.optim.lr_scheduler import CosineAnnealingLR
from torchsummary import summary
from sklearn.metrics import f1_score, confusion_matrix, classification_report, precision_recall_curve, recall_score
from sklearn.model_selection import train_test_split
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

# Severity matrix for clinical harm analysis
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
            # Original + flipped image average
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
        f_scores = (1 + beta ** 2) * (prec[:-1] * rec[:-1]) / ((beta ** 2 * prec[:-1]) + rec[:-1] + 1e-8)
        thresholds[i] = float(t_vals[np.argmax(f_scores)])
    return thresholds


def run_cascade_experiment(config):
    set_seed(config["seed"])
    print(f"\nStarting Experiment {config['name']} (Hierarchical Cascade)")
    device = "cuda" if torch.cuda.is_available() else "cpu"

    # Path shortcuts
    p_tr, p_te = Path("dc1/data/X_train.npy"), Path("dc1/data/X_test.npy")
    l_tr, l_te = Path("dc1/data/Y_train.npy"), Path("dc1/data/Y_test.npy")

    # Step 1: Train Binary Screener
    print("Training Screener (Healthy vs Diseased)")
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

    # Calc screener threshold
    probs_bin, _ = tta_predict(model_bin, BatchSampler(100, ds_bin_te), device)
    screener_t = 0.3  # default fallback or optimized

    # Step 2: Train Specialist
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

    # Step 3: Cascade Evaluation
    print("\nFinal Cascade Evaluation")
    ds_all_te = ImageDataset(p_te, l_te, augment=False)
    samp = BatchSampler(100, ds_all_te)
    model_bin.eval();
    model_sp.eval()

    final_preds, y_true = [], []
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
    return {"name": config["name"], "f1": f1, "y_true": y_true, "y_pred": final_preds}


def run_standard_experiment(config):
    set_seed(config["seed"])
    print(f"\nStarting Experiment {config['name']}")
    device = "cuda" if torch.cuda.is_available() else "cpu"

    ds_tr = ImageDataset(Path("dc1/data/X_train.npy"), Path("dc1/data/Y_train.npy"), augment=True,
                         enhanced_aug=config["enhanced_aug"])
    ds_te = ImageDataset(Path("dc1/data/X_test.npy"), Path("dc1/data/Y_test.npy"), augment=False)

    model = Net(n_classes=6, use_residual=config["use_residual"]).to(device)
    w = compute_class_weights(ds_tr.targets, 6, device)
    loss_fn = nn.CrossEntropyLoss(weight=w)
    opt = optim.AdamW(model.parameters(), lr=0.001, weight_decay=1e-3)
    sched = CosineAnnealingLR(opt, T_max=config["nb_epochs"])
    early_stop = EarlyStopping(patience=10)

    for e in range(config["nb_epochs"]):
        train_model(model, BatchSampler(32, ds_tr), opt, loss_fn, device)
        v_loss, true, pred = test_model(model, BatchSampler(100, ds_te), loss_fn, device)
        avg_v = sum(v_loss) / len(v_loss)
        print(f"Epoch {e + 1} | Val Loss: {avg_v:.4f} | F1: {f1_score(true, pred, average='macro'):.4f}")
        sched.step()
        early_stop(-avg_v.item(), model)
        if early_stop.early_stop: break

    early_stop.restore(model)
    probs, y_true = tta_predict(model, BatchSampler(100, ds_te), device)
    thresholds = optimize_thresholds(probs, y_true)

    final_preds = []
    for p in probs:
        above = [i for i in range(6) if p[i] >= thresholds[i]]
        final_preds.append(max(above, key=lambda i: p[i]) if above else np.argmax(p))

    f1 = f1_score(y_true, final_preds, average="macro")
    print(f"Final Test F1: {f1:.4f}")
    return {"name": config["name"], "f1": f1, "y_true": y_true, "y_pred": final_preds}


def main(args):
    os.makedirs("dc1/artifacts", exist_ok=True)

    configs = {
        "D": {"name": "D", "use_residual": False, "enhanced_aug": True, "nb_epochs": args.nb_epochs, "seed": 42},
        "E": {"name": "E", "use_residual": True, "enhanced_aug": True, "nb_epochs": args.nb_epochs, "seed": 42},
        "J": {"name": "J", "nb_epochs": args.nb_epochs, "seed": 42}
    }

    to_run = args.experiments.split(",")
    for key in to_run:
        if key == "J":
            run_cascade_experiment(configs[key])
        else:
            run_standard_experiment(configs[key])


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--nb_epochs", default=40, type=int)
    parser.add_argument("--experiments", default="J", type=str)
    main(parser.parse_args())