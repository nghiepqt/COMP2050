import os
import numpy as np
import pandas as pd
import torch
import joblib

# Import custom BaselineMLP class
from model import BaselineMLP

class IntrusionPredictor:
    """
    Inference class to predict if new network flow data is an Attack or Normal.
    """
    def __init__(self, model_path, assets_path, hidden_dims=[64, 32]):
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        print(f"[*] Loading assets. Using device: {self.device}")
        
        # 1. Load the preprocessor assets (scaler and categorical encoders)
        if not os.path.exists(assets_path):
            raise FileNotFoundError(f"[!] Preprocessor assets not found at: {assets_path}. Please run train.py first.")
        assets = joblib.load(assets_path)
        self.scaler = assets["scaler"]
        self.categorical_encoders = assets["categorical_encoders"]
        self.categorical_cols = assets["categorical_cols"]
        self.numerical_cols = assets["numerical_cols"]
        
        # Determine features size
        input_dim = len(self.numerical_cols) + len(self.categorical_cols)
        
        # 2. Re-create and load the trained model
        if not os.path.exists(model_path):
            raise FileNotFoundError(f"[!] Model file not found at: {model_path}. Please run train.py first.")
        
        self.model = BaselineMLP(input_dim=input_dim, hidden_dims=hidden_dims)
        self.model.load_state_dict(torch.load(model_path, map_location=self.device))
        self.model.to(self.device)
        self.model.eval()
        print("[+] Model and preprocessing assets loaded successfully!")
        
    

    def predict(self, raw_sample_dict):
        """
        Predicts intrusion class for a single raw sample dict.
        
        Parameters:
        -----------
        raw_sample_dict : dict
            A dictionary containing column-name to value mapping for a single network flow.
            
        Returns:
        --------
        prediction : str
            Specific class name (e.g., "Benign", "DoS", "Exploits")
        probability : float
            Confidence probability score (0.0 to 1.0)
        """
        # Class names mapping from Readme.txt
        class_names = ["Benign", "Analysis", "Backdoor", "DoS", "Exploits", "Fuzzers", "Generic", "Reconnaissance", "Shellcode", "Worms"]
        
        # Convert dictionary to a 1-row pandas DataFrame
        df_sample = pd.DataFrame([raw_sample_dict])
        
        # Preprocess the sample
        x_tensor = self.preprocess_new_data(df_sample).to(self.device)
        
        # Run inference
        with torch.no_grad():
            logits = self.model(x_tensor)
            probs = torch.softmax(logits, dim=1).cpu().numpy()[0]
            pred_idx = np.argmax(probs)
            
        prediction = class_names[pred_idx]
        probability = probs[pred_idx]
        return prediction, probability

if __name__ == "__main__":
    # Test script with a raw sample from dataset if exists
    base_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    model_file = os.path.join(base_dir, "results", "model.pth")
    assets_file = os.path.join(base_dir, "results", "preprocessor_assets.joblib")
    data_file = os.path.join(base_dir, "dataset", "Data.csv")
    
    if os.path.exists(model_file) and os.path.exists(assets_file):
        predictor = IntrusionPredictor(model_file, assets_file)
        
        # Fetch one raw row from dataset as an example
        if os.path.exists(data_file):
            print("\n[*] Loading a raw sample from dataset for testing...")
            df = pd.read_csv(data_file, nrows=1)
            raw_sample = df.iloc[0].to_dict()
            
            print("[*] Sample flow parameters:")
            # Display first 5 parameters for inspection
            for k, v in list(raw_sample.items())[:5]:
                print(f"    - {k}: {v}")
            print("    ...")
            
            # Predict
            pred, prob = predictor.predict(raw_sample)
            print(f"\n[+] Prediction result: {pred} (Confidence/Probability: {prob*100:.2f}%)")
        else:
            print("[!] Data.csv not found to fetch sample, skipping mock test.")
    else:
        print("[!] Model assets not found. Please run train.py first to generate model.pth and preprocessor_assets.joblib.")