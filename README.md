# Network Intrusion Detection & Malware Classification with PyTorch MLP (CIC-UNSW-NB15)

This repository contains a modular PyTorch implementation of a Multi-Layer Perceptron (MLP) for multi-class network intrusion and malware classification on the **CIC-UNSW-NB15** dataset.

The project features a complete machine learning pipeline: robust preprocessing, handling of extreme class imbalances, training over multiple randomized seeds, hyperparameter optimization, batch inference on large-scale raw data, and statistical evaluation.

---

## Key Features

* **Dual Architecture Design (`model.py`):**
  * `BaselineMLP`: A modular feed-forward network architecture.
  * `VariantMLP`: Extends the baseline model by implementing **Logit-Adjusted Softmax** and a custom **Class-Weighted Cross Entropy Loss** to tackle class imbalance bias.
* **Streamlined Preprocessing (`preprocessing.py`):** Imputes missing values, encodes categorical columns, standardizes numerical features, and creates Train/Val/Test splits with proper stratification.
* **Large-scale Data Splitting (`split_raw.py`):** Splits massive raw CSV flow files (like `CICFlowMeter_out.csv` (~1.9 GB)) into smaller parts using memory-efficient file streaming.
* **Multi-Run Experiments (`train.py`):** Trains both baseline and variant models over **5 random seeds** (`42`, `123`, `2026`, `777`, `999`) to obtain statistically robust aggregates (Mean ± Std, Variance, Delta Mean %).
* **Cross-Split Aggregated Evaluation (`evaluate.py`):** Evaluates all saved checkpoints on 5 randomly selected raw test splits, producing statistical reports and confusion matrix averages.
* **Hyperparameter Optimization (`sweep_tau.py`):** Sweeps the scaling factor $\tau$ (logit adjustment factor) to study its sensitivity against model stability.
* **Double Inference Modes:**
  * **Online / Single-sample (`predict.py`):** For real-time inference on a single connection flow (returns predictions + confidence score).
  * **Offline / Batch (`predict_raw.py`):** Memory-efficient chunk-by-chunk batch prediction on raw files to prevent Out-Of-Memory (OOM) errors.

---

## Project Structure

```text
COMP2050/
├── Project/
│   ├── dataset/
│   │   ├── Readme.txt            (Class mapping documentation)
│   │   ├── Label.csv             (Labels mapping: 0 for Benign, 1-9 for Attacks)
│   │   ├── Data.csv              (Feature values)
│   │   └── split/                (Sub-directory containing split raw CSV files)
│   ├── models/                   (Saved weights for each seed)
│   │   ├── baseline/             (baseline_seed_*.pth)
│   │   └── variant/              (variant_seed_*.pth)
│   ├── results/                  (Output CSV statistics and evaluation plots)
│   │   ├── aggregated_statistics.csv
│   │   ├── metrics_statistical_summary.csv
│   │   ├── per_class_f1_summary.csv
│   │   ├── test_aggregated_statistics.csv
│   │   ├── macro_f1_boxplot.png
│   │   ├── per_class_f1_bar.png
│   │   ├── normalized_confusion_matrices.png
│   │   └── ...
│   └── src/
│       ├── model.py              (Model classes)
│       ├── preprocessing.py      (Preprocessing pipeline)
│       ├── split_raw.py          (File streaming chunk-splitter)
│       ├── train.py              (Seed-based training and stats aggregation)
│       ├── evaluate.py           (Validation across test splits)
│       ├── metrics_calc.py       (Centralized metric calculations)
│       ├── plot.py               (Data visualization module)
│       ├── sweep_tau.py          (Hyperparameter sweep over tau)
│       ├── predict.py            (Online single-sample inference)
│       └── predict_raw.py        (Offline batch-processing prediction)
├── .gitignore                    (Configured to ignore datasets, model checkpoints, and environments)
├── README.md                     (This documentation)
└── requirements.txt              (Python dependencies)
```

---

## Installation

1. **Clone the repository:**
   ```bash
   git clone <your-repository-url>
   cd COMP2050
   ```

2. **Set up a virtual environment:**
   ```bash
   python3 -m venv .venv
   source .venv/bin/activate
   ```

3. **Install dependencies:**
   ```bash
   pip install -r requirements.txt
   ```

---

## Dataset Setup

Before running the scripts, make sure the dataset files are downloaded and placed in the `Project/dataset/` directory.

* **Source URL:** [Canada Institute of Cybersecurity (UNB)](https://www.unb.ca/cic/datasets/cic-unsw-nb15.html)
* **Expected path:**
  * `Project/dataset/Data.csv`
  * `Project/dataset/Label.csv`
  * `Project/dataset/CICFlowMeter_out.csv` *(Optional, used for splitting and batch predictions)*

---

## How to Run

### 1. Split a Large Raw Dataset (Optional)
If you have a massive raw dataset that needs splitting into smaller, manageable CSV files for testing:
```bash
python3 Project/src/split_raw.py
```
This splits the file into multiple numbered files inside `Project/dataset/split/`.

### 2. Run Preprocessing Check
To verify that feature mapping, label encoding, scaling, and splitting logic are operating correctly:
```bash
python3 Project/src/preprocessing.py
```

### 3. Run Experiments (Train Baseline & Variant Models)
Train both baseline and variant architectures across 5 seeds:
```bash
python3 Project/src/train.py
```
This script will:
* Train models over **5 runs** with seeds `42`, `123`, `2026`, `777`, `999`.
* Output aggregated metrics (Mean ± Std, Variance) comparing both architectures.
* Save checkpoints in `Project/models/` and export visualization figures to `Project/results/`.

### 4. Evaluate Checkpoints on Test Splits
Evaluate all 10 trained checkpoints against 5 random splits of the test set:
```bash
python3 Project/src/evaluate.py
```
Outputs statistical comparisons and F1-score details by class into `Project/results/`.

### 5. Hyperparameter Sweep
Perform a sensitivity sweep over the logit adjustment scaling factor $\tau$:
```bash
python3 Project/src/sweep_tau.py
```
This generates boxplots and tables detailing F1-Score variance across $\tau \in \{0.3, 0.5, 0.7, 1.0\}$.

### 6. Perform Predictions

* **For Online Inference (Single connection flow):**
  ```bash
  python3 Project/src/predict.py
  ```
* **For Batch Inference (Large raw CSV logs):**
  ```bash
  python3 Project/src/predict_raw.py
  ```
  *(Processes chunk-by-chunk and appends IP, Port, Timestamp, and predicted labels to `Project/results/raw_predictions.csv`)*
