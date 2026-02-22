import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path

def run_ultimate_eda():
    print("--- Starting Professional Technical Analysis ---")
    
    # 1. Load Data
    x_train = np.load(Path("dc1/data/X_train.npy"))
    y_train = np.load(Path("dc1/data/Y_train.npy"))
    
    disease_map = {0: "Atelectasis", 1: "Effusion", 2: "Infiltration", 
                   3: "No Finding", 4: "Nodule", 5: "Pneumothorax"}

    # 2. THE PATHOLOGY GALLERY: Show examples of EVERY class
    print("[1] Generating Full Pathology Gallery...")
    fig, axes = plt.subplots(6, 4, figsize=(12, 18))
    for i in range(6):
        idxs = np.where(y_train == i)[0][:4]
        for j, idx in enumerate(idxs):
            axes[i, j].imshow(x_train[idx].squeeze(), cmap='bone')
            if j == 0:
                axes[i, j].set_ylabel(disease_map[i], fontsize=12, fontweight='bold')
            axes[i, j].set_xticks([])
            axes[i, j].set_yticks([])
    
    plt.suptitle("Clinical Gallery: Visual Comparison of all 6 Classes", fontsize=16)
    plt.tight_layout(rect=[0, 0.03, 1, 0.95])
    plt.savefig("artifacts/pathology_gallery.png")
    print("-> Saved: artifacts/pathology_gallery.png")

    # 3. CLASS-SPECIFIC MEANS: Do different diseases look different on average?
    print("[2] Computing Class-Specific Averages...")
    fig, axes = plt.subplots(1, 6, figsize=(20, 5))
    
    # Compute the global mean for a healthy lung first
    normal_mean = np.mean(x_train[y_train == 3], axis=0).squeeze()

    for i in range(6):
        class_mean = np.mean(x_train[y_train == i], axis=0).squeeze()
        # We show the DIFFERENCE from normal to highlight the disease pattern
        diff = class_mean - normal_mean
        im = axes[i].imshow(diff, cmap='RdBu_r', vmin=-20, vmax=20)
        axes[i].set_title(disease_map[i])
        axes[i].axis('off')
    
    plt.suptitle("Feature Analysis: Deviation from 'Normal' Lung (Mean Difference)", fontsize=16)
    plt.colorbar(im, ax=axes.ravel().tolist(), label="Pixel Intensity Difference")
    plt.savefig("artifacts/class_differences.png")
    print("-> Saved: artifacts/class_differences.png")

    # 4. Final Verification: Data Distribution (The hard numbers)
    print("\n[3] Final Class Statistics:")
    for i in range(6):
        count = np.sum(y_train == i)
        print(f"Index {i} ({disease_map[i]:<15}): {count} samples")

if __name__ == "__main__":
    run_ultimate_eda()