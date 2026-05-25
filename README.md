# Intrusion Detection with PyTorch MLP (CIC-UNSW-NB15)

This repository contains a modular PyTorch implementation of a Multi-Layer Perceptron (MLP) for binary malware/intrusion classification on the **CIC-UNSW-NB15** dataset structure. 

The project performs comprehensive preprocessing, handles class imbalance/infinite values, splits the dataset into Train/Val/Test subsets, trains a baseline MLP model over multiple randomized runs to calculate robust performance statistics, and logs the results.

---

## Project Structure

```text
COMP2050/
├── Project/
│   ├── dataset/
│   │   ├── Readme.txt
│   │   ├── Label.csv         (Labels mapping: 0 for Benign, 1-9 for Attacks)
│   │   └── Data.csv          (Feature values)
│   ├── notebooks/            (Experimental Jupyter Notebooks)
│   ├── result/               (Outputs/Checkpoints)
│   ├── results/
│   │   └── experiment_results.csv (CSV log containing metrics from all runs)
│   └── src/
│       ├── model.py          (PyTorch BaselineMLP architecture & variations)
│       ├── preprocessing.py  (Data loading, cleaning, scaling, and splitting)
│       └── train.py          (Multi-run train loop & statistical analysis)
├── .gitignore                (Configured to ignore large datasets & environments)
├── README.md                 (This documentation)
└── requirements.txt          (Python dependencies)
```

---

## Dataset Setup

To run the experiments, please download the dataset files and place them in the `Project/dataset/` directory.

### Download Link
* **Dataset Download URL (From Canada Institute of Cybersecurity):** `https://www.unb.ca/cic/datasets/cic-unsw-nb15.html`

### Expected Files
Once downloaded, ensure your `Project/dataset/` directory contains:
* `Data.csv` (Features dataset, ~196 MB)
* `Label.csv` (Target labels, ~895 KB)
* `CICFlowMeter_out.csv` *(Optional/If applicable, ~1.91 GB)*

---

## Installation

1. **Clone the repository:**
   ```bash
   git clone <your-repository-url>
   cd COMP2050
   ```

2. **Set up a virtual environment (optional but recommended):**
   ```bash
   python3 -m venv .venv
   source .venv/bin/activate
   ```

3. **Install the dependencies:**
   ```bash
   pip install -r requirements.txt
   ```

---

## How to Run

### 1. Data Preprocessing (Standalone Check)
You can run the preprocessor directly to verify if the files are loaded and split correctly:
```bash
python Project/src/preprocessing.py
```
This will automatically:
* Identify and label-encode categorical columns.
* Standardize numerical columns.
* Split data into **Train (70%)**, **Validation (10%)**, and **Test (20%)** sets.
* Output class distributions and tensor shapes.

### 2. Run Experiments & Train MLP
To train the model and generate performance statistics:
```bash
python Project/src/train.py
```
By default, this script will:
* Train the `BaselineMLP` model over **5 runs** with different random seeds (`42`, `100`, `2026`, `999`, `123`) to ensure statistical reliability.
* Print training and validation losses at each epoch.
* Evaluate the model on the test set for every run.
* Compute and print aggregated statistics (Mean, Standard Deviation, and Variance) for:
  * **Accuracy**
  * **Precision**
  * **Recall**
  * **F1-Score**
* Save the run logs and statistics summary into `Project/results/experiment_results.csv`.

This project is still under development so expect many updates to come
