import os
import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path

def run_ultimate_eda():
    
    os.makedirs("artifacts", exist_ok=True)
    
    # Load Data
    data_dir = Path("dc1/data")

        
    x_train = np.load(data_dir / "X_train.npy")
    y_train = np.load(data_dir / "Y_train.npy")
    
    disease_map = {0: "Atelectasis", 1: "Effusion", 2: "Infiltration", 
                   3: "No Finding", 4: "Nodule", 5: "Pneumothorax"}

    # Class Distribution 
    print("Generating Class Distribution Plot...")
    classes, counts = np.unique(y_train, return_counts=True)
    total_samples = len(y_train)
    
    plt.figure(figsize=(10, 6))
    colors = ['#e74c3c' if i != 3 else '#2ecc71' for i in classes] # Green for healthy, Red for sick
    bars = plt.bar([disease_map[c] for c in classes], counts, color=colors)
    plt.title("Class Imbalance: Healthy vs Pathological", fontsize=14, pad=15)
    plt.ylabel("Number of X-Rays", fontsize=12)
    plt.xticks(rotation=15)
    
    # Add exact counts and percentages above the bars
    for bar, count in zip(bars, counts):
        percentage = (count / total_samples) * 100
        plt.text(bar.get_x() + bar.get_width()/2., bar.get_height() + 50,
                 f'{count}\n({percentage:.1f}%)', ha='center', va='bottom', fontsize=10)
    
    plt.tight_layout()
    plt.savefig("artifacts/1_class_imbalance.png", dpi=150)
    
    # Pixel Intensity Histogram 
    print("Computing Pixel Intensity Histogram...")
    plt.figure(figsize=(8, 4))
    # Random subset
    subset_x = x_train[np.random.choice(len(x_train), 2000, replace=False)]
    plt.hist(subset_x.flatten(), bins=50, color='#34495e', alpha=0.8)
    plt.title("Pixel Intensity Distribution (0-255)", fontsize=14)
    plt.xlabel("Pixel Value (0 = Black/Background, 255 = White/Bone)")
    plt.ylabel("Frequency")
    plt.grid(axis='y', alpha=0.3)
    plt.tight_layout()
    plt.savefig("artifacts/2_pixel_histogram.png", dpi=150)

    # Global Alignment (Mean/Variance) 
    print("Computing Global Alignment & Variance...")
    mean_img = np.mean(x_train, axis=0).squeeze()
    std_img = np.std(x_train, axis=0).squeeze()
    
    fig, axes = plt.subplots(1, 2, figsize=(12, 5))
    axes[0].imshow(mean_img, cmap='bone')
    axes[0].set_title("Average Patient (Mean)", fontsize=14)
    axes[0].axis('off')
    
    im_std = axes[1].imshow(std_img, cmap='inferno')
    axes[1].set_title("Spatial Variance (Std Dev)", fontsize=14)
    axes[1].axis('off')
    fig.colorbar(im_std, ax=axes[1], fraction=0.046, pad=0.04)
    
    plt.tight_layout()
    plt.savefig("artifacts/3_data_alignment.png", dpi=150)

    # Difference Maps (Pathology Signatures)
    print("Generating Pathology Difference Maps...")
    fig, axes = plt.subplots(1, 6, figsize=(20, 4))
    
    # Baseline: Mean of "No Finding"
    normal_mean = np.mean(x_train[y_train == 3], axis=0).squeeze()

    for i in range(6):
        class_mean = np.mean(x_train[y_train == i], axis=0).squeeze()
        diff = class_mean - normal_mean
        
        # Red = Denser tissue (fluid/mass), Blue = Less dense (air)
        im = axes[i].imshow(diff, cmap='RdBu_r', vmin=-15, vmax=15)
        axes[i].set_title(disease_map[i], fontsize=12, fontweight='bold')
        axes[i].axis('off')
    
    plt.suptitle("Pathology Signatures: Average Difference from 'No Finding'", fontsize=16, y=1.05)
    cbar_ax = fig.add_axes([0.15, 0.05, 0.7, 0.05])
    fig.colorbar(im, cax=cbar_ax, orientation='horizontal', label="Intensity Difference (Red = Fluid/Mass, Blue = Air)")
    plt.savefig("artifacts/4_difference_maps.png", bbox_inches='tight', dpi=150)

    # Clinical Gallery
    print("Generating Clinical Gallery...")
    fig, axes = plt.subplots(6, 4, figsize=(10, 15))
    for i in range(6):
        idxs = np.where(y_train == i)[0][:4]
        for j, idx in enumerate(idxs):
            axes[i, j].imshow(x_train[idx].squeeze(), cmap='bone')
            if j == 0:
                axes[i, j].set_ylabel(disease_map[i], fontsize=12, fontweight='bold')
            axes[i, j].set_xticks([])
            axes[i, j].set_yticks([])
    
    plt.suptitle("Clinical Gallery: Visual Similarity at 128x128", fontsize=16, y=0.98)
    plt.tight_layout()
    plt.savefig("artifacts/5_pathology_gallery.png", dpi=150)

    print("\nAll 5 EDA artifacts saved to 'artifacts/' folder.")

if __name__ == "__main__":
    run_ultimate_eda()