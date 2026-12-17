
# Advanced Data-Challenge Group13
## Matteo Melis, Jorrit Bijlsma, Max Colin, Mees ten Thije, Artur Jedliński, Clement Klein

This repository contains the final codebase for the TU/e course **JBG040 Advanced Data Challenge**. This Sprint 3 release marks the completion of our investigation into ethically-aligned AI for chest X-ray classification.

![Chest X-rays go to a screener; images it flags as diseased go to a five-class specialist, the rest are No Finding, and the clinical harm matrix compares the cascade with the six-class baseline](docs/diagram.png)
*How it works, as of 17 Dec 2026. Source: [docs/diagram.html](docs/diagram.html).*

## Sprint 3: From Technical Ceiling to Ethical Triage
In Sprint 2, we established a high-performing VGG-GAP baseline. For Sprint 3, our research pivoted toward resolving the fundamental tension between statistical accuracy and clinical safety (Non-Maleficence). We explored whether architectural complexity or decision logic could overcome the constraints of low-resolution (128x128) medical data.

### Key Experiments & Findings:
*   **Experiment D (The Baseline Ceiling):** Our most statistically balanced model. It utilizes a 4.7M parameter VGG-GAP backbone with advanced augmentation and Cosine Annealing, reaching an F1-score of **0.433**.
*   **Experiment E (The Negative Finding):** We tested adding Residual Blocks (doubling parameters to 11M). Our results proved that for this specific dataset size and resolution, architectural depth leads to **overfitting**, actually degrading the recall of critical pathologies.
*   **Experiment J (The Hierarchical Cascade - Ethical Optimum):** Our final recommendation. We implemented a clinical triage pipeline: a binary "Screener" followed by a "Specialist" model. This approach **nearly doubled the recall for Infiltration (Pneumonia) from 24.3% to 42.2%**, effectively reducing fatal clinical harm to 0.00 in our harm analysis, despite a lower aggregate F1-score.

## Technical & Ethical Implementation
*   **Hierarchical Cascade Routing:** A dual-model system that mimics real-world clinical workflows.
*   **Clinical Harm Matrix:** A customized evaluation framework that weights misclassifications by their real-world medical severity.
*   **Grad-CAM Interpretability:** Visual evidence of model focus, used to assess the risks of Automation Bias in focal lesions like nodules.
*   **F-Beta Decision Calibration:** Post-hoc threshold optimization using asymmetric $\beta$ values to prioritize recall for life-threatening conditions (e.g., Pneumothorax $\beta=2.0$).
*   **Test-Time Augmentation (TTA):** Robustness-driven inference by averaging predictions across multiple image orientations.

## Code Structure
*   **`final_sprint_3.py`:** The final primary orchestrator. Capable of running Experiments D, E, or J and automatically generating the full suite of scientific artifacts.
*   **`dc1/net.py`:** Contains the optimized VGG-GAP architecture and the Residual Block modules.
*   **`dc1/image_dataset.py`:** Handles data loading, contrast enhancement (CLAHE), and the custom routing logic for the Hierarchical Cascade.
*   **`dc1/train_test.py`:** Core training loop and multi-class inference logic.
*   **`dc1/early_stopping.py`:** Monitors validation loss to restore the best performing weights and prevent overfitting.
*   **`eda.py`:** Diagnostic tool for dataset distribution and pixel intensity analysis (from Sprint 1).

## How to Run the Pipeline
**Requirements:** Use **Python 3.11** and preferably **PyCharm** as the IDE.

**1. Environment Setup**
Install all necessary libraries:
```bash
pip install -r requirements.txt
```

**2. Reproducing Sprint 3 Results**
The entry point is `final_sprint_3.py`. You can select specific experiments using the `--experiments` flag.

*   **To run the Recommended Cascade Model (Experiment J):**
```bash
python final_sprint_3.py --nb_epochs 40 --experiments J
```

*   **To run the full Comparative Study (D, E, and J):**
```bash
python final_sprint_3.py --nb_epochs 40 --experiments D,E,J
```

All generated plots (Learning Curves, Confusion Matrices, Harm Matrices, Grad-CAMs) are saved in the `artifacts/` folder. Model weights are saved in `model_weights/`.
