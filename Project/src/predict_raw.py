import os
import pandas as pd
import numpy as np
import torch
import joblib

# Import the custom model class
# pyrefly: ignore [missing-import]
from model import BaselineMLP

def predict_raw_dataset(raw_csv_path, output_csv_path, model_path, assets_path, chunk_size=50000):
    """
    Reads a large raw CSV dataset in chunks, preprocesses it, makes predictions using the trained model,
    and writes the predictions to a new output CSV file.
    
    Parameters:
    -----------
    raw_csv_path : str
        Path to the raw input CSV (e.g., CICFlowMeter_out.csv)
    output_csv_path : str
        Path to save the prediction results
    model_path : str
        Path to the trained PyTorch model (.pth)
    assets_path : str
        Path to the preprocessor assets (.joblib)
    chunk_size : int
        Number of rows to process at a time (saves memory)
    """
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"[*] Using device: {device}")
    
    # 1. Load preprocessor assets
    if not os.path.exists(assets_path):
        raise FileNotFoundError(f"[!] Preprocessor assets not found at {assets_path}. Train the model first.")
    print(f"[*] Loading preprocessor assets from {assets_path}...")
    assets = joblib.load(assets_path)
    scaler = assets["scaler"]
    categorical_encoders = assets["categorical_encoders"]
    categorical_cols = assets["categorical_cols"]
    numerical_cols = assets["numerical_cols"]
    
    # Ordered features as they were during training
    feature_order = numerical_cols + categorical_cols
    input_dim = len(feature_order)
    
    # Class names mapping
    class_names = ["Benign", "Analysis", "Backdoor", "DoS", "Exploits", "Fuzzers", "Generic", "Reconnaissance", "Shellcode", "Worms"]
    
    # 2. Load trained model
    if not os.path.exists(model_path):
        raise FileNotFoundError(f"[!] Trained model not found at {model_path}. Train the model first.")
    print(f"[*] Loading model from {model_path}...")
    model = BaselineMLP(input_dim=input_dim, hidden_dims=[64, 32])
    model.load_state_dict(torch.load(model_path, map_location=device), strict=False)
    model.to(device)
    model.eval()
    
    # Check if input file exists
    if not os.path.exists(raw_csv_path):
        raise FileNotFoundError(f"[!] Raw dataset not found at {raw_csv_path}")
        
    print(f"[*] Starting predictions on {raw_csv_path}...")
    print(f"[*] Results will be saved to {output_csv_path}")
    
    # Clean output file if it already exists
    if os.path.exists(output_csv_path):
        os.remove(output_csv_path)
        
    # 3. Process the file in chunks (prevents Out-Of-Memory errors)
    first_chunk = True
    
    # We count total lines to show a progress bar (optional, might take time on huge files,
    # so we'll just show the chunk iteration progress instead)
    try:
        # Read the file in chunks
        reader = pd.read_csv(raw_csv_path, chunksize=chunk_size)
        
        for i, chunk in enumerate(reader):
            print(f"\n[*] Processing chunk {i+1}...")
            
            # Keep track of structural columns to identify flows in output (e.g., IPs, ports, flow ID, Timestamp)
            # Find any identifier columns if they exist in this raw dataset
            id_cols = [c for c in ['Flow ID', 'Source IP', 'Source Port', 'Destination IP', 'Destination Port', 'Protocol', 'Timestamp'] if c in chunk.columns]
            df_info = chunk[id_cols].copy() if len(id_cols) > 0 else pd.DataFrame(index=chunk.index)
            
            # Verify if all required features exist in the raw chunk
            missing_features = [col for col in feature_order if col not in chunk.columns]
            if len(missing_features) > 0:
                # If some features are missing in this raw dataset, add them filled with 0
                for col in missing_features:
                    chunk[col] = 0.0
            
            # Align features
            df_features = chunk[feature_order].copy()
            
            # Clean infinite values and NaNs
            df_features = df_features.replace([np.inf, -np.inf], np.nan)
            
            # Impute missing values using training means
            for col in df_features.columns:
                if col in numerical_cols:
                    col_mean = scaler.mean_[numerical_cols.index(col)] if col in numerical_cols else 0.0
                    df_features[col] = df_features[col].fillna(col_mean)
                elif col in categorical_cols:
                    df_features[col] = df_features[col].fillna("missing")
            
            # Label encode categorical columns
            for col in categorical_cols:
                if col in categorical_encoders:
                    le = categorical_encoders[col]
                    df_features[col] = df_features[col].astype(str).map(
                        lambda s: le.transform([s])[0] if s in le.classes_ else -1
                    )
            
            # Scale numerical columns
            if len(numerical_cols) > 0:
                df_features[numerical_cols] = scaler.transform(df_features[numerical_cols])
            
            # Convert to PyTorch Tensor
            X_tensor = torch.tensor(df_features.values, dtype=torch.float32).to(device)
            
            # Predict
            with torch.no_grad():
                logits = model(X_tensor)
                probs = torch.softmax(logits, dim=1).cpu().numpy()
                pred_indices = np.argmax(probs, axis=1)
                max_probs = np.max(probs, axis=1)
            
            # Add predictions to identifying info dataframe
            df_info['Predicted_Probability'] = max_probs
            df_info['Prediction_Label'] = pred_indices
            df_info['Prediction_Class'] = [class_names[idx] for idx in pred_indices]
            
            # If the raw dataset has ground truth 'Label' column, keep it for reference/comparison
            if 'Label' in chunk.columns:
                df_info['True_Label'] = chunk['Label'].values
            
            # Append predictions of this chunk to the output CSV file
            df_info.to_csv(output_csv_path, mode='a', header=first_chunk, index=False)
            first_chunk = False
            
            print(f"[+] Chunk {i+1} completed. Predictions appended.")
            
        print(f"\n[+] Batch prediction finished successfully! Results saved to: {output_csv_path}")
        
    except Exception as e:
        print(f"\n[!] An error occurred during batch prediction: {e}")

if __name__ == "__main__":
    base_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    
    # Path to the large 1.9 GB raw flow file
    raw_file = os.path.join(base_dir, "dataset", "CICFlowMeter_out.csv")
    
    # Destination path for prediction results
    output_file = os.path.join(base_dir, "results", "raw_predictions.csv")
    
    # Model and Preprocessor paths
    model_file = os.path.join(base_dir, "results", "model.pth")
    assets_file = os.path.join(base_dir, "results", "preprocessor_assets.joblib")
    
    if os.path.exists(raw_file):
        # We process a small test chunk size here (e.g. 50000). You can increase or decrease this.
        predict_raw_dataset(raw_file, output_file, model_file, assets_file, chunk_size=50000)
    else:
        print(f"[!] Raw dataset file not found at: {raw_file}")
