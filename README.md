# Data-Challenge-1-Group13
## Matteo Melis, Bijlsma Jorrit, Colin Max, Thije ook genoemd Boonkkamp - Mees ten, Artur Jedliński, Clement Klein

This repository contains the codebase for the TU/e course JBG040 Advanced Data Challenge. 
Please read this document carefully to understand our project structure and execution pipeline.

## Code Structure
The codebase is structured into multiple files based on their functionality. As part of Sprint 1, we have extended the template to include deeper data diagnostics and clinical evaluation metrics.

- `main.py`: The orchestrator script. We updated the paths to run seamlessly from the project root. It initializes the model, handles the training loop, and saves artifacts.
- `eda.py`: A custom exploratory data analysis script we wrote to evaluate class imbalance, pixel intensity distributions, and spatial pathology signatures.
- `dc1/net.py`: Contains the neural network architecture (currently the baseline CNN, which our EDA identified as having a feature bottleneck).
- `dc1/train_test.py`: Handles the training and testing phases. **We  modified the testing logic to output a Per-Class Clinical Sensitivity (Recall) Report**, as global loss/accuracy is misleading on an imbalanced medical dataset.
- `dc1/batch_sampler.py` & `dc1/image_dataset.py`: Handles data loading and batching.

## Data Setup Instructions
To run this project, you need the subset of the ChestX-ray14 dataset provided in the course:
1. Log in to Canvas, go to course JBG040 (2025-3) Advanced Data Challenge.
2. Go to the Files page. 
3. Download the four files `X_test.npy`, `X_train.npy`, `Y_test.npy`, and `Y_train.npy`.
4. Ensure there is a folder called `data` inside the `dc1/` directory.
5. Move the downloaded files to `dc1/data/`. 

Your structure should look like this: `JBG040-Group13/dc1/data/X_train.npy`

## How to Run the Pipeline
**As the interpreter, please select Python 3.11, as some packages are incompatible with newer Python versions.**

**1. Run the Exploratory Data Analysis (EDA)**
To generate the diagnostic plots used in our Sprint 1 analysis (class imbalance, visual difficulty, difference maps):
```bash
python eda.py
```
*This will create a suite of analytical plots in the `/artifacts/` folder.*

**2. Run the Training and Evaluation Pipeline**
To train the baseline model and view our custom Clinical Sensitivity Report:
```bash
python main.py
```
This script will:
- Check for GPU acceleration (CUDA/MPS) and load the datasets.
- Train the `Net` model.
- Evaluate the model on the test set, outputting a detailed sensitivity breakdown for each of the 6 thoracic classes.
- Save the loss plots in `artifacts/` and the trained weights in `model_weights/`.

## Environment Setup Instructions
We recommend setting up a virtual Python environment to install the package and its dependencies. Execute `pip install -r requirements.txt` in the command line.
```

## GitHub Setup & Collaboration
1. The repository is set to **private** and named **JBG040-Group13**.
2. All group members, our tutor, and the teachers (`arthurvancamp` and `justyna2000`) have been added as collaborators.
3. For ongoing Sprints, we will use branch protection on `main` and utilize feature branches (e.g., `feature/resnet-implementation`) to review code via Pull Requests before merging.

## Submission Instructions
After each sprint, we submit our code by creating a release on GitHub.
1. We make sure that the code is running without issues and that everything is pushed to the `main` branch.
2. Go to *Releases* -> *Draft a new release*.
3. Tag the release as **SprintX** (e.g., `Sprint1`).
4. Title the release **Group 13 Sprint X**.
5. Publish the release and submit the link to Canvas.

## Mypy
The codebase includes support for full typehints, enabling the use of `mypy` for static type checking. Executing `mypy` increases confidence in the correctness of the code before testing it. 

## Argparse
Argparse functionality is included in the `main.py` file, allowing arguments to be passed from the command line.