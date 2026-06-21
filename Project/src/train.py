import os
import random
import numpy as np
import pandas as pd
import torch
import torch.optim as optim
from torch.utils.data import TensorDataset, DataLoader
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, balanced_accuracy_score, confusion_matrix
import joblib

# Import user-defined modules in src
from preprocessing import CICUNSWPreprocessor
from model import BaselineMLP, VariantMLP
from plot import plot_macro_f1_boxplot, plot_per_class_f1_bar, plot_confusion_matrices

# Define class names mapping from Readme.txt
CLASS_NAMES = ["Benign", "Analysis", "Backdoor", "DoS", "Exploits", "Fuzzers", "Generic", "Reconnaissance", "Shellcode", "Worms"]

def set_seed(seed):
    """
    Sets random seeds to ensure reproducibility and control experimental runs.
    """
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False

def train_single_run(model_type, X_train, y_train, X_val, y_val, X_test, y_test, input_dim, seed, class_counts, epochs=10, batch_size=1024, lr=0.001):
    """
    Performs training and evaluation of a single model type in a single experiment run.
    
    Returns:
    --------
    metrics : dict
        Evaluation metrics on the Test set.
    cm : np.ndarray
        Confusion matrix on the Test set.
    """
    set_seed(seed)
    print(f"\n>>> Training {model_type.upper()} Model (Seed: {seed})")
    
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    
    train_dataset = TensorDataset(X_train, y_train)
    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True)
    
    # Initialize the appropriate model
    if model_type.lower() == 'baseline':
        model = BaselineMLP(input_dim=input_dim, hidden_dims=[64, 32], output_dim=10).to(device)
    elif model_type.lower() == 'variant':
        model = VariantMLP(input_dim=input_dim, class_counts=class_counts, tau=1.0).to(device)
    else:
        raise ValueError(f"[!] Unknown model type: {model_type}")
        
    optimizer = optim.Adam(model.parameters(), lr=lr)
    
    # Training loop
    for epoch in range(1, epochs + 1):
        model.train()
        running_loss = 0.0
        for batch_X, batch_y in train_loader:
            batch_X, batch_y = batch_X.to(device), batch_y.to(device)
            
            optimizer.zero_grad()
            outputs = model(batch_X)
            loss = model.compute_loss(outputs, batch_y)
            loss.backward()
            optimizer.step()
            
            running_loss += loss.item() * batch_X.size(0)
            
        epoch_train_loss = running_loss / len(train_dataset)
        
        # Validation evaluation
        model.eval()
        with torch.no_grad():
            X_val_dev = X_val.to(device)
            y_val_dev = y_val.to(device)
            val_outputs = model(X_val_dev)
            epoch_val_loss = model.compute_loss(val_outputs, y_val_dev).item()
            
        if epoch % 2 == 0 or epoch == 1:
            print(f"    Epoch [{epoch:02d}/{epochs:02d}] - Train Loss: {epoch_train_loss:.5f} - Val Loss: {epoch_val_loss:.5f}")
            
    # Evaluation on Test set
    model.eval()
    with torch.no_grad():
        X_test_dev = X_test.to(device)
        test_outputs = model(X_test_dev)
        preds = test_outputs.argmax(dim=1).cpu().numpy()
        targets = y_test.numpy()
        
    # Calculate performance metrics
    acc = accuracy_score(targets, preds)
    bal_acc = balanced_accuracy_score(targets, preds)
    prec = precision_score(targets, preds, average='macro', zero_division=0)
    rec = recall_score(targets, preds, average='macro', zero_division=0)
    f1 = f1_score(targets, preds, average='macro', zero_division=0)
    
    # Calculate per-class F1-score
    per_class_f1 = f1_score(targets, preds, average=None, zero_division=0)
    
    # Compute confusion matrix
    cm = confusion_matrix(targets, preds, labels=list(range(10)))
    
    # Print summary of the run
    print(f"    [+] Run Results: Acc: {acc:.4f} | Bal Acc: {bal_acc:.4f} | Macro F1: {f1:.4f}")
    
    run_metrics = {
        "accuracy": acc,
        "balanced_accuracy": bal_acc,
        "precision": prec,
        "recall": rec,
        "f1": f1,
        "per_class_f1": per_class_f1
    }
    
    return run_metrics, cm, model

# Visualization functions are imported from plot.py

def analyze_and_format_stats(baseline_results, variant_results):
    """
    Computes statistical Mean, Std, and Variance across runs, formats them, and returns a comparison DataFrame.
    """
    metrics = ["accuracy", "balanced_accuracy", "precision", "recall", "f1"]
    
    comparison_data = []
    
    for metric in metrics:
        b_vals = [r[metric] for r in baseline_results]
        v_vals = [r[metric] for r in variant_results]
        
        # Calculate stats for Baseline
        b_mean, b_std, b_var = np.mean(b_vals), np.std(b_vals), np.var(b_vals)
        # Calculate stats for Variant
        v_mean, v_std, v_var = np.mean(v_vals), np.std(v_vals), np.var(v_vals)
        
        comparison_data.append({
            "Metric": metric.replace("_", " ").title(),
            "Baseline (Mean ± Std)": f"{b_mean:.5f} ± {b_std:.5f}",
            "Baseline Variance": f"{b_var:.2e}",
            "Variant (Mean ± Std)": f"{v_mean:.5f} ± {v_std:.5f}",
            "Variant Variance": f"{v_var:.2e}",
            "Delta Mean (%)": f"{(v_mean - b_mean)*100:+.2f}%"
        })
        
    df_comparison = pd.DataFrame(comparison_data)
    return df_comparison

def main():
    base_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    data_file = os.path.join(base_dir, "dataset", "Data.csv")
    label_file = os.path.join(base_dir, "dataset", "Label.csv")
    results_dir = os.path.join(base_dir, "results")
    os.makedirs(results_dir, exist_ok=True)
    
    # 1. Preprocess data (Split into Train, Validation, and Test sets)
    preprocessor = CICUNSWPreprocessor(data_file, label_file, test_size=0.2, val_size=0.1)
    X_train, y_train, X_val, y_val, X_test, y_test = preprocessor.prepare_data()
    
    input_dim = X_train.shape[1]
    
    # Calculate training class counts dynamically
    class_counts = []
    for i in range(10):
        count = torch.sum(y_train == i).item()
        class_counts.append(count)
    print(f"[+] Calculated training class counts: {class_counts}")
    
    # 2. Fixed random seeds for N = 5 runs
    seeds = [42, 123, 2026, 777, 999]
    
    baseline_runs = []
    variant_runs = []
    
    # Initialize empty sum matrices to compute the average confusion matrices
    baseline_cm_sum = np.zeros((10, 10))
    variant_cm_sum = np.zeros((10, 10))
    
    # Keep track of models for saving weights
    last_baseline_model = None
    last_variant_model = None
    
    # 3. Perform the 5-seed evaluation loop
    for seed in seeds:
        # Run Baseline Model
        b_metrics, b_cm, b_model = train_single_run(
            model_type='baseline',
            X_train=X_train, y_train=y_train,
            X_val=X_val, y_val=y_val,
            X_test=X_test, y_test=y_test,
            input_dim=input_dim,
            seed=seed,
            class_counts=class_counts
        )
        baseline_runs.append(b_metrics)
        baseline_cm_sum += b_cm
        last_baseline_model = b_model
        
        # Save Baseline checkpoint for this seed
        baseline_model_dir = os.path.join(base_dir, "models", "baseline")
        os.makedirs(baseline_model_dir, exist_ok=True)
        torch.save(b_model.state_dict(), os.path.join(baseline_model_dir, f"baseline_seed_{seed}.pth"))
        
        # Run Variant Model
        v_metrics, v_cm, v_model = train_single_run(
            model_type='variant',
            X_train=X_train, y_train=y_train,
            X_val=X_val, y_val=y_val,
            X_test=X_test, y_test=y_test,
            input_dim=input_dim,
            seed=seed,
            class_counts=class_counts
        )
        variant_runs.append(v_metrics)
        variant_cm_sum += v_cm
        last_variant_model = v_model
        
        # Save Variant checkpoint for this seed
        variant_model_dir = os.path.join(base_dir, "models", "variant")
        os.makedirs(variant_model_dir, exist_ok=True)
        torch.save(v_model.state_dict(), os.path.join(variant_model_dir, f"variant_seed_{seed}.pth"))

    # 4. Save trained models and preprocessor assets from the final run
    torch.save(last_baseline_model.state_dict(), os.path.join(results_dir, "model_baseline.pth"))
    torch.save(last_variant_model.state_dict(), os.path.join(results_dir, "model.pth")) # Saving variant as default model.pth
    
    preprocessor_assets = {
        "scaler": preprocessor.scaler,
        "categorical_encoders": preprocessor.categorical_encoders,
        "categorical_cols": preprocessor.categorical_cols,
        "numerical_cols": preprocessor.numerical_cols
    }
    joblib.dump(preprocessor_assets, os.path.join(results_dir, "preprocessor_assets.joblib"))
    print("\n[+] Model weights and preprocessor assets saved successfully.")

    # 5. Compute statistics and print comparison tables
    df_stats = analyze_and_format_stats(baseline_runs, variant_runs)
    
    print("\n" + "="*30 + " AGGREGATED STATISTICAL EVALUATION " + "="*30)
    print(df_stats.to_string(index=False))
    print("=" * 95)
    
    # Save statistics comparison table to CSV
    csv_stats_path = os.path.join(results_dir, "aggregated_statistics.csv")
    df_stats.to_csv(csv_stats_path, index=False)
    print(f"[+] Saved comparison statistics table to: {csv_stats_path}")
    
    # 6. Extract Per-Class F1-score Statistics
    baseline_per_class_f1s = np.array([r["per_class_f1"] for r in baseline_runs]) # (5, 10)
    variant_per_class_f1s = np.array([r["per_class_f1"] for r in variant_runs])   # (5, 10)
    
    base_class_mean = np.mean(baseline_per_class_f1s, axis=0)
    base_class_std = np.std(baseline_per_class_f1s, axis=0)
    
    var_class_mean = np.mean(variant_per_class_f1s, axis=0)
    var_class_std = np.std(variant_per_class_f1s, axis=0)
    
    # 7. Generate visualizations
    plot_macro_f1_boxplot(
        baseline_f1s=[r["f1"] for r in baseline_runs],
        variant_f1s=[r["f1"] for r in variant_runs],
        output_path=os.path.join(results_dir, "macro_f1_boxplot.png")
    )
    
    plot_per_class_f1_bar(
        base_mean=base_class_mean, base_std=base_class_std,
        var_mean=var_class_mean, var_std=var_class_std,
        class_names=CLASS_NAMES,
        output_path=os.path.join(results_dir, "per_class_f1_bar.png")
    )
    
    plot_confusion_matrices(
        base_cm_avg=baseline_cm_sum / len(seeds),
        var_cm_avg=variant_cm_sum / len(seeds),
        class_names=CLASS_NAMES,
        output_path=os.path.join(results_dir, "normalized_confusion_matrices.png")
    )
    print("\n[+] All visualization charts generated and saved successfully!")

if __name__ == "__main__":
    main()
