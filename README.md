

# Data-Challenge-1-Group13
## Matteo Melis, Jorrit Bijlsma, Max Colin, Mees ten Thije, Artur Jedliński, Clement Klein

This repository contains the codebase for the TU/e course JBG040 Advanced Data Challenge. Please read this document carefully to understand our project structure and the Sprint 2 pipeline.

## Sprint 2: Technical Strategy & Implementation
Following our Sprint 1 analysis, we identified that the baseline template was fundamentally flawed due to (1) a **144-feature architectural bottleneck** and (2) a **naive data sampler**.

For Sprint 2, we have executed a complete overhaul of the pipeline, guided by our Research Question on balancing technical performance with ethical safety. Our current implementation includes:

*   **Custom VGG-style Architecture (`dc1/net.py`):** A custom 5-block CNN with Global Average Pooling (GAP) that resolves the bottleneck and reduces overfitting. *(Source: Simonyan & Zisserman, 2014)*.
*   **Medical Preprocessing (`dc1/image_dataset.py`):** We have integrated **CLAHE** for medical-grade contrast enhancement and **Geometric Data Augmentation** to force model generalization.
*   **Cost-Sensitive Learning (`main.py`):** We abandoned undersampling and now train on 100% of the data using a **Square-Root Smoothed Weighted Cross-Entropy Loss**. *(Source: Buda et al., 2018)*.
*   **Advanced Optimization (`main.py`):** We use the **AdamW optimizer** with a **ReduceLROnPlateau scheduler** for stable, efficient convergence. *(Source: Loshchilov & Hutter, 2017)*.
*   **Professional Metrics (`main.py`, `train_test.py`):** Our pipeline now automatically generates a **Normalized Confusion Matrix** and **Macro F1-Score** learning curve, providing the exact artifacts needed for the Draft Report.

## Code Structure
*   **`main.py`:** The primary orchestrator. Runs the entire Sprint 2 training pipeline and generates all scientific artifacts.
*   **`eda.py`:** Our deep diagnostic tool from Sprint 1. Generates 5 detailed plots analyzing the dataset's properties.
*   **`threshold_optimizer.py`:** A script to calculate the mathematically optimal clinical thresholds for each disease using F-beta scores. (still to be done by some of you guys)
*   **`dc1/net.py`:** Contains our custom 5-block VGG-style architecture.
*   **`dc1/image_dataset.py`:** Handles data loading, now with CLAHE and Data Augmentation.
*   **`dc1/train_test.py`:** Contains the training loop and testing logic, which returns comprehensive label data for metric calculation.
*   **`dc1/focal_loss.py` & `dc1/early_stopping.py`:** Custom modules for advanced optimization, kept in the codebase for Sprint 3 experimentation.
*   **`ablation_run.py`:** ablation run for experiments.

## How to Run the Pipeline
**As the interpreter, please select Python 3.11.**

**1. Run the Exploratory Data Analysis (EDA)**
To regenerate the plots from our Sprint 1 analysis:
```bash
python eda.py
```
*This creates 5 PNGs in the `artifacts/` folder.*

**2. Run the Sprint 2 Training & Evaluation Pipeline**
To train the custom VGG model using our Cost-Sensitive Learning strategy:
```bash
# This uses our final Sprint 2 configuration
python main.py \
```
*This will print a list of the mathematically best thresholds for each disease.*

## Environment Setup
Set up a virtual environment and install dependencies.
```bash
pip install -r requirements.txt
pip install opencv-python-headless seaborn scikit-learn
# IMPORTANT: Use this line to force the correct NumPy version if you get errors
pip install "numpy<2"
```

## GitHub & Submission Instructions
*   **Collaboration:** We use feature branches and Pull Requests. All major changes must be reviewed before being merged into the `main` branch.
*   **Submission:** For the Sprint 2 deadline, we will create a GitHub release named **`Sprint2-Group13`** from the `main` branch and submit the link to Canvas.

---