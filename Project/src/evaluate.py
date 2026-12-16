import os
import numpy as np
import pandas as pd
import torch
import joblib

# Import model architecture and plotting functions
from model import BaselineMLP, VariantMLP
from plot import plot_macro_f1_boxplot, plot_per_class_f1_bar, plot_confusion_matrices
from metrics_calc import calculate_stat_summary, f1_per_class, compute_metrics

# Define class names mapping from Readme.txt
CLASS_NAMES = ["Benign", "Analysis", "Backdoor", "DoS", "Exploits", "Fuzzers", "Generic", "Reconnaissance", "Shellcode", "Worms"]

def load_and_preprocess_split(split_csv_path, assets, chunk_size=50000):
    """
    Loads a raw split file in chunks, preprocesses it, and returns
    X_tensor (torch.Tensor) and y_tensor (torch.Tensor).
    This code is AI generated
    """
    scaler = assets["scaler"]
    categorical_encoders = assets["categorical_encoders"]
    categorical_cols = assets["categorical_cols"]
    numerical_cols = assets["numerical_cols"]
    feature_order = numerical_cols + categorical_cols
    
    class_mapping = {
        "benign": 0, "analysis": 1, "backdoor": 2, "dos": 3,
        "exploits": 4, "fuzzers": 5, "generic": 6, 
        "reconnaissance": 7, "shellcode": 8, "worms": 9
    }
    
    all_X = []
    all_y = []
    
    reader = pd.read_csv(split_csv_path, chunksize=chunk_size)
    for chunk in reader:
        if 'Label' not in chunk.columns:
            raise ValueError(f"[!] Ground truth 'Label' column not found in split file: {split_csv_path}")
            
        # Map labels to 0-9
        y = chunk['Label'].astype(str).str.strip().str.lower().map(class_mapping).fillna(0).astype(int).values
        
        # Align features
        for col in feature_order:
            if col not in chunk.columns:
                chunk[col] = 0.0
                
        df_features = chunk[feature_order].copy()
        
        # Clean inf/NaN
        df_features = df_features.replace([np.inf, -np.inf], np.nan)
        for col in df_features.columns:
            if col in numerical_cols:
                col_mean = scaler.mean_[numerical_cols.index(col)] if col in numerical_cols else 0.0
                df_features[col] = df_features[col].fillna(col_mean)
            elif col in categorical_cols:
                df_features[col] = df_features[col].fillna("missing")
                
        # Label Encode
        for col in categorical_cols:
            if col in categorical_encoders:
                le = categorical_encoders[col]
                df_features[col] = df_features[col].astype(str).map(
                    lambda s: le.transform([s])[0] if s in le.classes_ else -1
                )
                
        # Scale
        if len(numerical_cols) > 0:
            df_features[numerical_cols] = scaler.transform(df_features[numerical_cols])
            
        all_X.append(df_features.values)
        all_y.append(y)
        
    X_all = np.vstack(all_X)
    y_all = np.concatenate(all_y)
    
    X_tensor = torch.tensor(X_all, dtype=torch.float32)
    y_tensor = torch.tensor(y_all, dtype=torch.long)
    
    return X_tensor, y_tensor

# Shared visualization functions are imported from plot.py


def main():
    # This main part is coded by myself. The output is formatted by AI
    base_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    split_dir = os.path.join(base_dir, "dataset", "split")
    results_dir = os.path.join(base_dir, "results")
    assets_path = os.path.join(results_dir, "preprocessor_assets.joblib")
    
    # 1. Pick 5 splits randomly and log them
    # Set seed to ensure the selection is reproducible, but random
    np.random.seed(42)
    all_part_indices = list(range(1, 16))
    selected_parts = sorted(np.random.choice(all_part_indices, 5, replace=False))
    selected_filenames = [f"CICFlowMeter_out_part_{part}.csv" for part in selected_parts]
    
    print("="*60)
    print("      EVALUATING MULTI-CLASS MODELS ON 5 RANDOM TEST SPLITS")
    print("="*60)
    print(f"[*] Chosen test splits for evaluation:")
    for fname in selected_filenames:
        print(f"    - {fname}")
        
    # 2. Load preprocessor assets
    if not os.path.exists(assets_path):
        raise FileNotFoundError(f"[!] Preprocessor assets not found at {assets_path}. Run train.py first.")
    assets = joblib.load(assets_path)
    
    # 3. Model setup and load
    seeds = [42, 123, 2026, 777, 999]
    baseline_dir = os.path.join(base_dir, "models", "baseline")
    variant_dir = os.path.join(base_dir, "models", "variant")
    
    baseline_eval_results = []
    variant_eval_results = []
    
    baseline_cm_sum = np.zeros((10, 10))
    variant_cm_sum = np.zeros((10, 10))
    
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"\n[*] Evaluating on device: {device}")
    
    # Load each split and run evaluations
    for part in selected_parts:
        filename = f"CICFlowMeter_out_part_{part}.csv"
        split_path = os.path.join(split_dir, filename)
        
        if not os.path.exists(split_path):
            print(f"[!] Split file {filename} not found at {split_path}, skipping.")
            continue
            
        print(f"\n>>> Loading and preprocessing raw split: {filename}...")
        X_test, y_test = load_and_preprocess_split(split_path, assets)
        X_test = X_test.to(device)
        input_dim = X_test.shape[1]
        
        # 3a. Evaluate 5 Baseline models on this split
        for seed in seeds:
            model_path = os.path.join(baseline_dir, f"baseline_seed_{seed}.pth")
            if not os.path.exists(model_path):
                print(f"    [!] Baseline checkpoint not found for seed {seed} at {model_path}")
                continue
                
            model = BaselineMLP(input_dim=input_dim, hidden_dims=[64, 32], output_dim=10).to(device)
            model.load_state_dict(torch.load(model_path, map_location=device))
            model.eval()
            
            with torch.no_grad():
                outputs = model(X_test)
                preds = outputs.argmax(dim=1).cpu().numpy()
                
            targets = y_test.numpy()
            
            metrics = compute_metrics(targets, preds)
            
            baseline_eval_results.append({
                "seed": seed,
                "split": filename,
                "accuracy": metrics["accuracy"],
                "balanced_accuracy": metrics["balanced_accuracy"],
                "precision": metrics["precision"],
                "recall": metrics["recall"],
                "f1": metrics["f1"],
                "per_class_f1": metrics["per_class_f1"]
            })
            baseline_cm_sum += metrics["confusion_matrix"]
            print(f"    - Baseline [Seed {seed:03d}]: Acc={metrics['accuracy']:.4f} | Bal Acc={metrics['balanced_accuracy']:.4f} | Macro F1={metrics['f1']:.4f}")
            
        # 3b. Evaluate 5 Variant models on this split
        class_counts = [250832, 270, 317, 3126, 21666, 20729, 3242, 11714, 1472, 172]
        for seed in seeds:
            model_path = os.path.join(variant_dir, f"variant_seed_{seed}.pth")
            if not os.path.exists(model_path):
                print(f"    [!] Variant checkpoint not found for seed {seed} at {model_path}")
                continue
                
            model = VariantMLP(input_dim=input_dim, class_counts=class_counts, tau=1.0).to(device)
            model.load_state_dict(torch.load(model_path, map_location=device))
            model.eval()
            
            with torch.no_grad():
                outputs = model(X_test)
                preds = outputs.argmax(dim=1).cpu().numpy()
                
            targets = y_test.numpy()
            
            metrics = compute_metrics(targets, preds)
            
            variant_eval_results.append({
                "seed": seed,
                "split": filename,
                "accuracy": metrics["accuracy"],
                "balanced_accuracy": metrics["balanced_accuracy"],
                "precision": metrics["precision"],
                "recall": metrics["recall"],
                "f1": metrics["f1"],
                "per_class_f1": metrics["per_class_f1"]
            })
            variant_cm_sum += metrics["confusion_matrix"]
            print(f"    - Variant  [Seed {seed:03d}]: Acc={metrics['accuracy']:.4f} | Bal Acc={metrics['balanced_accuracy']:.4f} | Macro F1={metrics['f1']:.4f}")
            
    if len(baseline_eval_results) == 0 or len(variant_eval_results) == 0:
        print("[!] No evaluation data collected. Check if model checkpoints are trained.")
        return
        
    # 4. Statistical Summary and Pandas Comparison DataFrame
    metrics = ["accuracy", "balanced_accuracy", "precision", "recall", "f1"]
    comparison_data = []
    
    for metric in metrics:
        b_vals = [r[metric] for r in baseline_eval_results]
        v_vals = [r[metric] for r in variant_eval_results]
        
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
    
    print("\n" + "="*30 + " TEST SET AGGREGATED STATISTICAL EVALUATION (5 SEEDS x 5 SPLITS) " + "="*30)
    print(df_comparison.to_string(index=False))
    print("=" * 115)
    
    # Save comparison stats to CSV
    csv_stats_path = os.path.join(results_dir, "test_aggregated_statistics.csv")
    df_comparison.to_csv(csv_stats_path, index=False)
    print(f"[+] Saved test set comparison statistics to: {csv_stats_path}")
    
    # 5. Calculate and print clean statistical summaries using the new metrics_calc module
    results_dict = {
        "baseline": baseline_eval_results,
        "variant": variant_eval_results
    }
    df_stat_summary = calculate_stat_summary(results_dict)
    
    # Extract Per-Class F1-score Statistics for plotting and class summaries
    baseline_per_class = np.array([r["per_class_f1"] for r in baseline_eval_results])
    variant_per_class = np.array([r["per_class_f1"] for r in variant_eval_results])
    
    df_class_f1_summary = f1_per_class(baseline_per_class, variant_per_class)
    
    # Print the two custom DataFrames
    print("\n" + "="*25 + " METRICS STATISTICAL SUMMARY (4 DECIMALS) " + "="*25)
    print(df_stat_summary.to_string(index=False))
    print("=" * 90)
    
    print("\n" + "="*25 + " PER-CLASS F1-SCORE SUMMARY (4 DECIMALS) " + "="*25)
    print(df_class_f1_summary.to_string(index=False))
    print("=" * 90)
    
    # Export these formatted DataFrames to CSV
    summary_csv_path = os.path.join(results_dir, "metrics_statistical_summary.csv")
    per_class_csv_path = os.path.join(results_dir, "per_class_f1_summary.csv")
    df_stat_summary.to_csv(summary_csv_path, index=False)
    df_class_f1_summary.to_csv(per_class_csv_path, index=False)
    print(f"[+] Saved metrics statistical summary CSV to: {summary_csv_path}")
    print(f"[+] Saved per-class F1-score summary CSV to: {per_class_csv_path}")
    
    # Extract Per-Class means/stds for plotting
    base_class_mean = np.mean(baseline_per_class, axis=0)
    base_class_std = np.std(baseline_per_class, axis=0)
    
    var_class_mean = np.mean(variant_per_class, axis=0)
    var_class_std = np.std(variant_per_class, axis=0)
    
    # 6. Generate visualizations for the test evaluations using the shared plot module
    plot_macro_f1_boxplot(
        baseline_f1s=[r["f1"] for r in baseline_eval_results],
        variant_f1s=[r["f1"] for r in variant_eval_results],
        output_path=os.path.join(results_dir, "test_macro_f1_boxplot.png"),
        title='Test Set Macro F1-Score Stability (5 Seeds x 5 Splits)',
        ylim=(0.20, 0.50)
    )
    
    plot_per_class_f1_bar(
        base_mean=base_class_mean, base_std=base_class_std,
        var_mean=var_class_mean, var_std=var_class_std,
        class_names=CLASS_NAMES,
        output_path=os.path.join(results_dir, "test_per_class_f1_bar.png"),
        title='Test Set Per-Class F1-Score Performance Comparison'
    )
    
    plot_confusion_matrices(
        base_cm_avg=baseline_cm_sum / len(baseline_eval_results),
        var_cm_avg=variant_cm_sum / len(variant_eval_results),
        class_names=CLASS_NAMES,
        output_path=os.path.join(results_dir, "test_normalized_confusion_matrices.png"),
        suptitle='Row-Normalized Confusion Matrix Heatmaps on Test Set (Recall by Class)',
        baseline_title='Baseline MLP: Normalized Confusion Matrix (Test)',
        variant_title='Variant MLP: Normalized Confusion Matrix (Test)'
    )
    print("\n[+] All test set evaluation charts generated and saved successfully!")

if __name__ == "__main__":
    main()
