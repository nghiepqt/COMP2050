import os
import random
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import TensorDataset, DataLoader
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score
import joblib

# Import user-defined modules in src
from preprocessing import CICUNSWPreprocessor
from model import BaselineMLP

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
        # Configure PyTorch to use deterministic algorithms
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False

def train_single_run(X_train, y_train, X_val, y_val, X_test, y_test, input_dim, seed, epochs=10, batch_size=1024, lr=0.001):
    """
    Performs training and evaluation of the model in a single experiment run with a specific random seed.
    
    Parameters:
    -----------
    X_train, y_train : torch.Tensor
        Training data
    X_val, y_val : torch.Tensor
        Validation data
    X_test, y_test : torch.Tensor
        Test data
    input_dim : int
        Number of input features
    seed : int
        Random seed for this run
    epochs : int
        Number of training epochs (defaults to 10)
    batch_size : int
        Batch size (defaults to 1024)
    lr : float
        Learning rate for the optimizer
        
    Returns:
    --------
    metrics : dict
        Dictionary containing Accuracy, Precision, Recall, and F1-score on the Test set
    model : nn.Module
        The trained PyTorch model object
    """
    # 1. Set seed for this run
    set_seed(seed)
    print(f"\n=================== RUN WITH SEED: {seed} ===================")
    
    # 2. Identify computation device (GPU or CPU)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"[*] Using device: {device}")
    
    # 3. Prepare DataLoader
    train_dataset = TensorDataset(X_train, y_train)
    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True)
    
    # 4. Initialize model
    model = BaselineMLP(input_dim=input_dim, hidden_dims=[64, 32], output_dim=10).to(device)
    
    # 5. Define Loss Function and Optimizer
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.Adam(model.parameters(), lr=lr)
    
    # 6. Training Loop
    for epoch in range(1, epochs + 1):
        model.train()
        running_loss = 0.0
        for batch_X, batch_y in train_loader:
            batch_X, batch_y = batch_X.to(device), batch_y.to(device)
            
            optimizer.zero_grad()
            outputs = model(batch_X)
            # targets for CrossEntropyLoss must be 1D class indices (shape: batch_size)
            loss = criterion(outputs, batch_y)
            loss.backward()
            optimizer.step()
            
            running_loss += loss.item() * batch_X.size(0)
            
        epoch_train_loss = running_loss / len(train_dataset)
        
        # Evaluate on the validation set after each epoch
        model.eval()
        with torch.no_grad():
            X_val_dev = X_val.to(device)
            y_val_dev = y_val.to(device)
            val_outputs = model(X_val_dev)
            epoch_val_loss = criterion(val_outputs, y_val_dev).item()
            
        if epoch % 2 == 0 or epoch == 1:
            print(f"Epoch [{epoch:02d}/{epochs:02d}] - Train Loss: {epoch_train_loss:.5f} - Val Loss: {epoch_val_loss:.5f}")
            
    # 7. Evaluation Loop on the Test set
    model.eval()
    with torch.no_grad():
        X_test_dev = X_test.to(device)
        test_outputs = model(X_test_dev)
        # Get class prediction with highest logit/probability
        preds = test_outputs.argmax(dim=1).cpu().numpy()
        targets = y_test.numpy()
        
    # 8. Compute performance metrics
    acc = accuracy_score(targets, preds)
    # Using 'macro' average for multi-class classification to treat all classes equally
    prec = precision_score(targets, preds, average='macro', zero_division=0)
    rec = recall_score(targets, preds, average='macro', zero_division=0)
    f1 = f1_score(targets, preds, average='macro', zero_division=0)
    
    print(f"[+] Run results (Seed {seed}) on Test set:")
    print(f"    - Accuracy (Micro):  {acc:.5f}")
    print(f"    - Precision (Macro): {prec:.5f}")
    print(f"    - Recall (Macro):    {rec:.5f}")
    print(f"    - F1-Score (Macro):  {f1:.5f}")
    
    return {"accuracy": acc, "precision": prec, "recall": rec, "f1": f1}, model

def main():
    # File paths
    base_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    data_file = os.path.join(base_dir, "dataset", "Data.csv")
    label_file = os.path.join(base_dir, "dataset", "Label.csv")
    
    # 1. Call preprocessing pipeline to load and preprocess data (3-way split)
    preprocessor = CICUNSWPreprocessor(data_file, label_file, test_size=0.2, val_size=0.1)
    X_train, y_train, X_val, y_val, X_test, y_test = preprocessor.prepare_data()
    
    input_dim = X_train.shape[1]
    
    # 2. Define list of random seeds
    seeds = [42, 100, 2026, 999, 123]
    num_runs = len(seeds)
    results = []
    last_model = None
    
    # 3. Run experiments N times
    for i, seed in enumerate(seeds):
        run_metrics, trained_model = train_single_run(
            X_train, y_train, X_val, y_val, X_test, y_test, 
            input_dim=input_dim, 
            seed=seed, 
            epochs=10, 
            batch_size=1024, 
            lr=0.001
        )
        results.append(run_metrics)
        last_model = trained_model
            
    # 4. Extract metrics and calculate statistics (Mean & Std/Variance)
    accs = [r["accuracy"] for r in results]
    precs = [r["precision"] for r in results]
    recs = [r["recall"] for r in results]
    f1s = [r["f1"] for r in results]
    
    # Calculate automatically using NumPy
    mean_acc, std_acc = np.mean(accs), np.std(accs)
    mean_prec, std_prec = np.mean(precs), np.std(precs)
    mean_rec, std_rec = np.mean(recs), np.std(recs)
    mean_f1, std_f1 = np.mean(f1s), np.std(f1s)
    
    # Calculate Variance (std^2)
    var_acc = np.var(accs)
    var_prec = np.var(precs)
    var_rec = np.var(recs)
    var_f1 = np.var(f1s)
    
    # 5. Display statistical results on screen
    print("\n" + "="*25 + " AGGREGATED EXPERIMENTAL RESULTS " + "="*25)
    print(f"Total number of experimental runs (N): {num_runs}")
    print(f"Seeds: {seeds}\n")
    print(f"{'Metric':<18} | {'Mean':<18} | {'Std Dev':<20} | {'Variance':<18}")
    print("-" * 80)
    print(f"{'Accuracy':<18} | {mean_acc:<18.5f} | {std_acc:<20.5f} | {var_acc:<18.5e}")
    print(f"{'Precision':<18} | {mean_prec:<18.5f} | {std_prec:<20.5f} | {var_prec:<18.5e}")
    print(f"{'Recall':<18} | {mean_rec:<18.5f} | {std_rec:<20.5f} | {var_rec:<18.5e}")
    print(f"{'F1-Score':<18} | {mean_f1:<18.5f} | {std_f1:<20.5f} | {var_f1:<18.5e}")
    print("=" * 80)
    
    # 6. Create results directory and save results log
    results_dir = os.path.join(base_dir, "results")
    os.makedirs(results_dir, exist_ok=True)
    
    # Save the last trained model weights
    model_path = os.path.join(results_dir, "model.pth")
    torch.save(last_model.state_dict(), model_path)
    print(f"[+] Saved trained model weights to: {model_path}")
    
    # Save the scaler and encoders from the preprocessor
    preprocessor_assets = {
        "scaler": preprocessor.scaler,
        "categorical_encoders": preprocessor.categorical_encoders,
        "categorical_cols": preprocessor.categorical_cols,
        "numerical_cols": preprocessor.numerical_cols
    }
    assets_path = os.path.join(results_dir, "preprocessor_assets.joblib")
    joblib.dump(preprocessor_assets, assets_path)
    print(f"[+] Saved preprocessor assets (scaler/encoders) to: {assets_path}")

    # Create dataframe for detailed results of each run
    df_runs = pd.DataFrame(results)
    df_runs.index.name = "Run"
    df_runs.insert(0, "Seed", seeds)
    
    # Create summary row
    summary_data = {
        "Seed": "SUMMARY",
        "accuracy": f"{mean_acc:.5f} ± {std_acc:.5f}",
        "precision": f"{mean_prec:.5f} ± {std_prec:.5f}",
        "recall": f"{mean_rec:.5f} ± {std_rec:.5f}",
        "f1": f"{mean_f1:.5f} ± {std_f1:.5f}"
    }
    df_summary = pd.DataFrame([summary_data])
    
    # Concatenate and write to CSV log
    df_final = pd.concat([df_runs, df_summary], ignore_index=True)
    csv_path = os.path.join(results_dir, "experiment_results.csv")
    df_final.to_csv(csv_path, index=False)
    print(f"\n[+] Saved statistics results log successfully to: {csv_path}")

if __name__ == "__main__":
    main()
