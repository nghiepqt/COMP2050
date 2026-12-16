import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, balanced_accuracy_score, confusion_matrix

"This code is AI generated"

def calculate_stat_summary(results_dict):
    """
    Calculates the mean and standard deviation for 5 key metrics across all runs/seeds
    for both Baseline and Variant models.
    
    Parameters:
    - results_dict (dict): A dictionary containing run histories, structured as:
      {
          "baseline": [ {"accuracy": val, "balanced_accuracy": val, ...}, ... ],
          "variant": [ {"accuracy": val, "balanced_accuracy": val, ...}, ... ]
      }
      
    Returns:
    - pd.DataFrame: A formatted DataFrame with columns:
      ['Metric', 'Baseline Mean', 'Baseline Std', 'Variant Mean', 'Variant Std']
      where all float values are formatted to 4 decimal places as strings.
    
    This code is AI generated.
    """
    # Define mapping from result dict keys to clean metric names
    metric_keys = ["accuracy", "balanced_accuracy", "precision", "recall", "f1"]
    metric_names = [
        "Accuracy (Micro)",
        "Balanced Accuracy",
        "Macro Precision",
        "Macro Recall",
        "Macro F1-Score"
    ]
    
    summary_rows = []
    
    for key, name in zip(metric_keys, metric_names):
        # Extract values for baseline and variant
        baseline_vals = [run[key] for run in results_dict.get("baseline", []) if key in run]
        variant_vals = [run[key] for run in results_dict.get("variant", []) if key in run]
        
        # If no values found, return placeholders
        if not baseline_vals or not variant_vals:
            summary_rows.append({
                "Metric": name,
                "Baseline Mean": "N/A",
                "Baseline Std": "N/A",
                "Variant Mean": "N/A",
                "Variant Std": "N/A"
            })
            continue
            
        # Convert to numpy array to ensure clean computation
        b_arr = np.array(baseline_vals, dtype=float)
        v_arr = np.array(variant_vals, dtype=float)
        
        # Calculate mean and standard deviation (std)
        b_mean, b_std = np.mean(b_arr), np.std(b_arr)
        v_mean, v_std = np.mean(v_arr), np.std(v_arr)
        
        # Append formatted results
        summary_rows.append({
            "Metric": name,
            "Baseline Mean": f"{b_mean:.4f}",
            "Baseline Std": f"{b_std:.4f}",
            "Variant Mean": f"{v_mean:.4f}",
            "Variant Std": f"{v_std:.4f}"
        })
        
    return pd.DataFrame(summary_rows)

def f1_per_class(baseline_per_class_f1, variant_per_class_f1):
    """
    Computes per-class F1-score mean and standard deviation across all runs
    for both Baseline and Variant models.
    
    Parameters:
    - baseline_per_class_f1 (array-like): F1 scores of shape (N, 10) for baseline.
    - variant_per_class_f1 (array-like): F1 scores of shape (N, 10) for variant.
    
    Returns:
    - pd.DataFrame: Formatted DataFrame with columns:
      ['Class ID', 'Class Name', 'Baseline F1 Mean', 'Baseline F1 Std', 'Variant F1 Mean', 'Variant F1 Std']
      where all float values are formatted to 4 decimal places as strings.

    This code is implemented by myself
    """
    class_mapping = {
        0: "Benign",
        1: "Analysis",
        2: "Backdoor",
        3: "DoS",
        4: "Exploits",
        5: "Fuzzers",
        6: "Generic",
        7: "Reconnaissance",
        8: "Shellcode",
        9: "Worms"
    }
    
    # Convert inputs to numpy arrays
    b_arr = np.asarray(baseline_per_class_f1, dtype=float)
    v_arr = np.asarray(variant_per_class_f1, dtype=float)
    
    # Safety checks
    if b_arr.ndim != 2 or b_arr.shape[1] != 10:
        raise ValueError(f"baseline_per_class_f1 must be 2D with shape (N, 10), got {b_arr.shape}")
    if v_arr.ndim != 2 or v_arr.shape[1] != 10:
        raise ValueError(f"variant_per_class_f1 must be 2D with shape (N, 10), got {v_arr.shape}")
        
    # Calculate mean and std along axis 0 (across runs)
    b_means = np.mean(b_arr, axis=0)
    b_stds = np.std(b_arr, axis=0)
    v_means = np.mean(v_arr, axis=0)
    v_stds = np.std(v_arr, axis=0)
    
    rows = []
    for class_id in range(10):
        rows.append({
            "Class ID": class_id,
            "Class Name": class_mapping[class_id],
            "Baseline F1 Mean": f"{b_means[class_id]:.4f}",
            "Baseline F1 Std": f"{b_stds[class_id]:.4f}",
            "Variant F1 Mean": f"{v_means[class_id]:.4f}",
            "Variant F1 Std": f"{v_stds[class_id]:.4f}"
        })
        
    return pd.DataFrame(rows)

def compute_metrics(targets, preds):
    """
    Helper function to calculate all evaluation metrics for a set of predictions.
    This code is implemented by myself
    """
    labels = list(range(10))
    acc = accuracy_score(targets, preds)
    bal_acc = balanced_accuracy_score(targets, preds)
    prec = precision_score(targets, preds, labels=labels, average='macro', zero_division=0)
    rec = recall_score(targets, preds, labels=labels, average='macro', zero_division=0)
    f1 = f1_score(targets, preds, labels=labels, average='macro', zero_division=0)
    per_class_f1 = f1_score(targets, preds, labels=labels, average=None, zero_division=0)
    cm = confusion_matrix(targets, preds, labels=labels)
    
    return {
        "accuracy": acc,
        "balanced_accuracy": bal_acc,
        "precision": prec,
        "recall": rec,
        "f1": f1,
        "per_class_f1": per_class_f1,
        "confusion_matrix": cm
    }

