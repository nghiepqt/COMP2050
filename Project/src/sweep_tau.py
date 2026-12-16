import os
import random
import numpy as np
import pandas as pd
import torch
import torch.optim as optim
from torch.utils.data import TensorDataset, DataLoader
from sklearn.metrics import f1_score, accuracy_score, balanced_accuracy_score, precision_score, recall_score
import matplotlib.pyplot as plt
import joblib

# Import user-defined modules
from preprocessing import CICUNSWPreprocessor
from model import VariantMLP
from evaluate import load_and_preprocess_split

"""
This code is AI generated
"""

def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False

def train_and_eval_tau(tau, X_train, y_train, X_val, y_val, test_splits_paths, input_dim, seeds, class_counts, epochs=10, batch_size=1024, lr=0.001):
    """
    Trains the Variant MLP for a given tau across all 5 seeds,
    and evaluates each trained model on the 5 raw test splits.
    Returns all 25 individual Macro F1 scores (5 seeds x 5 splits).
    """
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    tau_results = []
    
    for seed in seeds:
        set_seed(seed)
        print(f"  [*] Training Variant (Tau: {tau:.1f}, Seed: {seed})...")
        
        # 1. Setup Data Loader
        train_dataset = TensorDataset(X_train, y_train)
        train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True)
        
        # 2. Initialize Model
        model = VariantMLP(input_dim=input_dim, class_counts=class_counts, tau=tau).to(device)
        optimizer = optim.Adam(model.parameters(), lr=lr)
        
        # 3. Train Loop
        for epoch in range(1, epochs + 1):
            model.train()
            for batch_X, batch_y in train_loader:
                batch_X, batch_y = batch_X.to(device), batch_y.to(device)
                
                optimizer.zero_grad()
                outputs = model(batch_X)
                loss = model.compute_loss(outputs, batch_y)
                loss.backward()
                optimizer.step()
        
        # 4. Evaluate on the 5 selected test splits
        model.eval()
        with torch.no_grad():
            for split_path in test_splits_paths:
                # Load split assets
                assets = {
                    "scaler": preprocessor_scaler,
                    "categorical_encoders": preprocessor_encoders,
                    "categorical_cols": preprocessor_cat_cols,
                    "numerical_cols": preprocessor_num_cols
                }
                X_test, y_test = load_and_preprocess_split(split_path, assets)
                X_test = X_test.to(device)
                
                outputs = model(X_test)
                preds = outputs.argmax(dim=1).cpu().numpy()
                targets = y_test.numpy()
                
                # Compute Macro F1
                f1 = f1_score(targets, preds, labels=list(range(10)), average='macro', zero_division=0)
                tau_results.append(f1)
                
    return tau_results

if __name__ == "__main__":
    base_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    data_file = os.path.join(base_dir, "dataset", "Data.csv")
    label_file = os.path.join(base_dir, "dataset", "Label.csv")
    split_dir = os.path.join(base_dir, "dataset", "split")
    results_dir = os.path.join(base_dir, "results")
    os.makedirs(results_dir, exist_ok=True)
    
    # 1. Preprocess data for training
    print("[*] Preprocessing training data...")
    preprocessor = CICUNSWPreprocessor(data_file, label_file, test_size=0.2, val_size=0.1)
    X_train, y_train, X_val, y_val, X_test, y_test = preprocessor.prepare_data()
    input_dim = X_train.shape[1]
    
    # Save preprocessor variables for evaluate mapping
    preprocessor_scaler = preprocessor.scaler
    preprocessor_encoders = preprocessor.categorical_encoders
    preprocessor_cat_cols = preprocessor.categorical_cols
    preprocessor_num_cols = preprocessor.numerical_cols
    
    # Calculate training class counts
    class_counts = []
    for i in range(10):
        count = torch.sum(y_train == i).item()
        class_counts.append(count)
        
    # 2. Identify the 5 selected test splits
    np.random.seed(42)
    all_part_indices = list(range(1, 16))
    selected_parts = sorted(np.random.choice(all_part_indices, 5, replace=False))
    selected_filenames = [f"CICFlowMeter_out_part_{part}.csv" for part in selected_parts]
    test_splits_paths = [os.path.join(split_dir, fname) for fname in selected_filenames]
    
    print(f"[+] Selected test splits for evaluation: {selected_filenames}")
    
    # 3. Define sweep parameters
    taus = [0.3, 0.5, 0.7, 1.0]
    seeds = [42, 123, 2026, 777, 999]
    
    sweep_results = {}
    
    # 4. Run Sweep Loop
    print("\n" + "="*50)
    print("      RUNNING HYPERPARAMETER SWEEP OVER TAU")
    print("="*50)
    for tau in taus:
        print(f"\n>>> Sweeping Tau = {tau:.1f}")
        tau_runs = train_and_eval_tau(
            tau=tau,
            X_train=X_train, y_train=y_train,
            X_val=X_val, y_val=y_val,
            test_splits_paths=test_splits_paths,
            input_dim=input_dim,
            seeds=seeds,
            class_counts=class_counts
        )
        sweep_results[tau] = tau_runs
        
    # 5. Format results and print comparison table
    summary_data = []
    print("\n" + "="*20 + " SWEEP RESULTS SUMMARY " + "="*20)
    for tau in taus:
        runs = sweep_results[tau]
        mean_f1 = np.mean(runs)
        std_f1 = np.std(runs)
        var_f1 = np.var(runs)
        summary_data.append({
            "Tau": tau,
            "Mean Macro F1": mean_f1,
            "Std Macro F1": std_f1,
            "Variance": var_f1
        })
        print(f"Tau: {tau:.1f} | Mean Macro F1: {mean_f1:.5f} ± {std_f1:.5f} | Var: {var_f1:.2e}")
    print("="*63)
    
    df_summary = pd.DataFrame(summary_data)
    df_summary.to_csv(os.path.join(results_dir, "tau_sweep_summary.csv"), index=False)
    
    # 6. Plot the sweep results (25 points per box)
    plt.figure(figsize=(8, 5.5))
    
    # Boxplot of the distributions across 25 runs (5 seeds x 5 splits) for each Tau
    plot_data = [sweep_results[tau] for tau in taus]
    
    # Custom colors and styles, using a triangle '^' for the mean to differentiate it from circles
    box = plt.boxplot(plot_data, patch_artist=True, tick_labels=[f"τ = {t:.1f}" for t in taus], showmeans=True, widths=0.4,
                      meanprops={"marker":"^", "markerfacecolor":"white", "markeredgecolor":"black", "markersize":"8"})
    
    colors = ['#b3cde3', '#8c96c6', '#88419d', '#1f4e79'] # Harmonious purple/blue gradient
    for patch, color in zip(box['boxes'], colors):
        patch.set_facecolor(color)
        patch.set_alpha(0.85)
        
    for median in box['medians']:
        median.set(color='red', linewidth=2)
        
    plt.title('Macro F1-Score Sensitivity to Logit Adjustment Scaling Factor (τ)', fontsize=13, fontweight='bold', pad=15)
    plt.ylabel('Macro F1-Score (5 Seeds x 5 Splits)', fontsize=12)
    plt.xlabel('Logit Adjustment Scaling Factor (τ)', fontsize=12, labelpad=10)
    plt.grid(axis='y', linestyle='--', alpha=0.5)
    plt.ylim(0.20, 0.50)  # Align with standard F1 plot bounds
    
    # Add mean label to legend using triangle symbol
    plt.plot([], [], '^', color='white', markeredgecolor='black', markersize=8, label='Mean')
    plt.plot([], [], '-', color='red', linewidth=2, label='Median')
    plt.legend(loc='upper right', fontsize=10)
    
    plt.tight_layout()
    plot_path = os.path.join(results_dir, "tau_sweep_macro_f1.png")
    plt.savefig(plot_path, dpi=300)
    plt.close()
    print(f"\n[+] Saved Sweep Sensitivity Plot to: {plot_path}")
    
    # Save raw seed run data for depth
    run_records = []
    for tau, runs in sweep_results.items():
        # Store individual splits (25 evaluations per tau)
        for idx, f1 in enumerate(runs):
            run_records.append({"Tau": tau, "Run_Index": idx, "Macro_F1": f1})
    df_runs = pd.DataFrame(run_records)
    df_runs.to_csv(os.path.join(results_dir, "tau_sweep_raw_runs.csv"), index=False)
    print("[+] Saved raw sweep runs data to CSV.")
