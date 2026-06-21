import os
import pandas as pd
import numpy as np
import torch
import joblib
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score

# Import model architecture
from model import BaselineMLP

def evaluate_raw_split(split_csv_path, model_path, assets_path, chunk_size=50000):
    """
    Runs model inference on a raw split CSV file in chunks and computes accuracy metrics
    by comparing model predictions with the ground truth 10-class labels.
    """
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    
    # 1. Load preprocessor assets
    assets = joblib.load(assets_path)
    scaler = assets["scaler"]
    categorical_encoders = assets["categorical_encoders"]
    categorical_cols = assets["categorical_cols"]
    numerical_cols = assets["numerical_cols"]
    feature_order = numerical_cols + categorical_cols
    
    # 2. Load trained model
    model = BaselineMLP(input_dim=len(feature_order), hidden_dims=[64, 32], output_dim=10)
    model.load_state_dict(torch.load(model_path, map_location=device))
    model.to(device)
    model.eval()
    
    all_preds = []
    all_targets = []
    
    # Class mapping from raw string to index 0-9
    class_mapping = {
        "benign": 0, "analysis": 1, "backdoor": 2, "dos": 3,
        "exploits": 4, "fuzzers": 5, "generic": 6, 
        "reconnaissance": 7, "shellcode": 8, "worms": 9
    }
    
    # Read the file in chunks to prevent memory overhead
    reader = pd.read_csv(split_csv_path, chunksize=chunk_size)
    
    for chunk in reader:
        # Check if ground truth 'Label' exists
        if 'Label' not in chunk.columns:
            raise ValueError(f"[!] Ground truth 'Label' column not found in split file: {split_csv_path}")
            
        # Map raw string labels to class indices (0-9)
        targets = chunk['Label'].astype(str).str.strip().str.lower().map(class_mapping).fillna(0).astype(int).values
        
        # Verify required features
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
                
        # StandardScaler transformation
        if len(numerical_cols) > 0:
            df_features[numerical_cols] = scaler.transform(df_features[numerical_cols])
            
        # Convert to Tensor
        X_tensor = torch.tensor(df_features.values, dtype=torch.float32).to(device)
        
        # Predict
        with torch.no_grad():
            logits = model(X_tensor)
            # argmax along the class dimension (dim=1) to get predicted class index
            preds = logits.argmax(dim=1).cpu().numpy()
            
        all_preds.extend(preds)
        all_targets.extend(targets)
        
    all_preds = np.array(all_preds)
    all_targets = np.array(all_targets)
    
    # Calculate metrics
    acc = accuracy_score(all_targets, all_preds)
    # Using 'macro' average to account for class imbalance
    prec = precision_score(all_targets, all_preds, average='macro', zero_division=0)
    rec = recall_score(all_targets, all_preds, average='macro', zero_division=0)
    f1 = f1_score(all_targets, all_preds, average='macro', zero_division=0)
    
    # Compute accuracy for each individual class
    class_accs = {}
    for class_name, class_idx in class_mapping.items():
        class_mask = (all_targets == class_idx)
        if np.sum(class_mask) > 0:
            class_preds = all_preds[class_mask]
            class_acc = np.mean(class_preds == class_idx)
            class_accs[class_name.capitalize()] = class_acc
        else:
            class_accs[class_name.capitalize()] = -1.0 # Class not present in this split
            
    return {
        "accuracy": acc,
        "precision": prec,
        "recall": rec,
        "f1": f1,
        "class_accs": class_accs,
        "total_samples": len(all_targets)
    }

def main():
    base_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    split_dir = os.path.join(base_dir, "dataset", "split")
    model_file = os.path.join(base_dir, "results", "model.pth")
    assets_file = os.path.join(base_dir, "results", "preprocessor_assets.joblib")
    
    # Evaluate part 1 and part 2 as requested by the user
    parts_to_evaluate = [1, 2]
    results = {}
    
    print("="*60)
    print("      EVALUATING MULTI-CLASS MODEL ON RAW SPLITS")
    print("="*60)
    
    for part in parts_to_evaluate:
        filename = f"CICFlowMeter_out_part_{part}.csv"
        file_path = os.path.join(split_dir, filename)
        
        if os.path.exists(file_path):
            print(f"[*] Evaluating model on: {filename}...")
            metrics = evaluate_raw_split(file_path, model_file, assets_file)
            results[filename] = metrics
            
            print(f"    - Total Samples: {metrics['total_samples']:,}")
            print(f"    - Accuracy (Micro):  {metrics['accuracy']:.5f}")
            print(f"    - Precision (Macro): {metrics['precision']:.5f}")
            print(f"    - Recall (Macro):    {metrics['recall']:.5f}")
            print(f"    - F1-Score (Macro):  {metrics['f1']:.5f}")
            print(f"    - Individual Class Accuracies:")
            for class_name, acc in metrics["class_accs"].items():
                if acc != -1.0:
                    print(f"         {class_name:<15}: {acc * 100:.2f}%")
                else:
                    print(f"         {class_name:<15}: N/A (0 samples)")
            print("-" * 50)
        else:
            print(f"[!] File not found: {filename}, skipping.")

if __name__ == "__main__":
    main()
