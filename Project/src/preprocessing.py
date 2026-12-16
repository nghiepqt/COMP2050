import os
import pandas as pd
import numpy as np
import torch
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, LabelEncoder

class CICUNSWPreprocessor:
    """
    Class managing the data preprocessing pipeline for the CIC-UNSW-NB15 dataset.
    Performs:
      1. Loading Data.csv and Label.csv
      2. Cleaning NaN and Infinite values
      3. Detecting and encoding Categorical columns
      4. Scaling Numerical columns
      5. Keeping multi-class labels (0-9)
      6. Splitting into Train/Val/Test sets
      7. Converting to PyTorch Tensors
    """
    def __init__(self, data_path, label_path, test_size=0.2, val_size=0.1, random_state=42):
        # This constructor is implemented by myself with AI support in formatting output
        self.data_path = data_path
        self.label_path = label_path
        self.test_size = test_size
        self.val_size = val_size
        self.random_state = random_state
        
        # Save scalers and encoders for reuse or inspection
        self.scaler = StandardScaler()
        self.categorical_encoders = {}
        self.categorical_cols = []
        self.numerical_cols = []
        
    def load_and_clean(self):
        """
        Loads raw data and cleans invalid values (NaN, inf)
        This is implemented by AI
        """
        print(f"[*] Loading data from {self.data_path}...")
        df_data = pd.read_csv(self.data_path)
        
        print(f"[*] Loading labels from {self.label_path}...")
        df_label = pd.read_csv(self.label_path)
        
        # Ensure that row counts match
        assert len(df_data) == len(df_label), "Data and label row counts do not match!"
        
        # 1. Handle infinite values and NaNs
        # Replace inf and -inf with NaN
        df_data = df_data.replace([np.inf, -np.inf], np.nan)
        
        # Fill NaN with the mean of the column
        # If the column contains only NaNs or is a categorical column where mean is not applicable, fill with 0 or mode
        for col in df_data.columns:
            if df_data[col].isnull().any():
                if np.issubdtype(df_data[col].dtype, np.number):
                    col_mean = df_data[col].mean()
                    # In case the column is entirely NaNs
                    if pd.isnull(col_mean):
                        df_data[col] = df_data[col].fillna(0)
                    else:
                        df_data[col] = df_data[col].fillna(col_mean)
                else:
                    # Fill with the mode (most frequent value) for categorical features
                    most_frequent = df_data[col].mode()
                    if not most_frequent.empty:
                        df_data[col] = df_data[col].fillna(most_frequent[0])
                    else:
                        df_data[col] = df_data[col].fillna("missing")
                        
        return df_data, df_label
        
    def process_features(self, df_data):
        """
        Detects feature types, applies Label Encoding to Categorical columns,
        and normalizes Numerical columns using StandardScaler.

        This is implemented by myself with AI support in formatting output
        """
        df_processed = df_data.copy()
        
        # Automatically classify Categorical and Numerical columns
        self.categorical_cols = df_processed.select_dtypes(include=['object', 'category']).columns.tolist()
        self.numerical_cols = df_processed.select_dtypes(include=[np.number]).columns.tolist()
        
        print(f"[+] Detected {len(self.categorical_cols)} Categorical columns: {self.categorical_cols}")
        print(f"[+] Detected {len(self.numerical_cols)} Numerical columns")
        
        # 1. Encode Categorical columns using LabelEncoder
        for col in self.categorical_cols:
            le = LabelEncoder()
            df_processed[col] = le.fit_transform(df_processed[col].astype(str))
            self.categorical_encoders[col] = le
            
        # 2. Scale Numerical columns using StandardScaler
        if len(self.numerical_cols) > 0:
            df_processed[self.numerical_cols] = self.scaler.fit_transform(df_processed[self.numerical_cols])
            
        return df_processed
        
    def preprocess_new_data(self, raw_df):
        """
        Preprocesses a new raw DataFrame to match the format of the training data.
        This is implemented by myself with AI support in formatting output
        """
        df_processed = raw_df.copy()
        
        # Clean infinite values and NaNs
        df_processed = df_processed.replace([np.inf, -np.inf], np.nan)
        
        # Handle missing values (NaN)
        for col in df_processed.columns:
            if col in self.numerical_cols:
                # pyrefly: ignore [unsupported-operation]
                col_mean = self.scaler.mean_[self.numerical_cols.index(col)] if col in self.numerical_cols else 0.0
                df_processed[col] = df_processed[col].fillna(col_mean)
            elif col in self.categorical_cols:
                df_processed[col] = df_processed[col].fillna("missing")
        
        # 1. Apply Categorical Label Encoders
        for col in self.categorical_cols:
            if col in self.categorical_encoders:
                le = self.categorical_encoders[col]
                # If a new unseen category appears, assign a default label or map it
                df_processed[col] = df_processed[col].astype(str).map(
                    lambda s: le.transform([s])[0] if s in le.classes_ else -1
                )
        
        # 2. Apply StandardScaler
        if len(self.numerical_cols) > 0:
            df_processed[self.numerical_cols] = self.scaler.transform(df_processed[self.numerical_cols])
            
        # Reorder columns to match the training data feature ordering
        feature_order = self.numerical_cols + self.categorical_cols
        X = df_processed[feature_order].values
        
        return torch.tensor(X, dtype=torch.float32)
        
    def transform_new_data(self, df_data):
        """
        Preprocesses new, unseen data using the ALREADY fitted scaler and label encoders.
        This is implemented by myself with AI support in formatting output
        """
        df_processed = df_data.copy()
        
        # 1. Clean NaNs and infs similarly to load_and_clean
        df_processed = df_processed.replace([np.inf, -np.inf], np.nan)
        for col in df_processed.columns:
            if df_processed[col].isnull().any():
                if col in self.numerical_cols:
                    col_mean = df_processed[col].mean()
                    if pd.isnull(col_mean):
                        df_processed[col] = df_processed[col].fillna(0)
                    else:
                        df_processed[col] = df_processed[col].fillna(col_mean)
                elif col in self.categorical_cols:
                    most_frequent = df_processed[col].mode()
                    if not most_frequent.empty:
                        df_processed[col] = df_processed[col].fillna(most_frequent[0])
                    else:
                        df_processed[col] = df_processed[col].fillna("missing")
        
        # 2. Apply the already-fitted label encoders
        for col in self.categorical_cols:
            if col in df_processed.columns:
                le = self.categorical_encoders[col]
                # Map unseen categories to the first class in the encoder to prevent ValueError.
                default_class = le.classes_[0]
                df_processed[col] = df_processed[col].astype(str).apply(
                    lambda x: le.transform([x])[0] if x in le.classes_ else le.transform([default_class])[0]
                )
                
        # 3. Apply the already-fitted scaler
        if len(self.numerical_cols) > 0:
            df_processed[self.numerical_cols] = self.scaler.transform(df_processed[self.numerical_cols])
            
        # Convert to PyTorch Tensor
        return torch.tensor(df_processed.values, dtype=torch.float32)
        
        
    def prepare_data(self):
        """
        Executes the entire pipeline and returns PyTorch Tensors
        This is implemented by myself with AI support in formatting output
        """
        df_data, df_label = self.load_and_clean()
        
        # Process features
        df_features = self.process_features(df_data)
        
        # Keep multi-class labels (0-9)
        labels = df_label['Label'].values
        
        # Convert to numpy arrays
        X = df_features.values
        y = labels
        
        print(f"[*] Total samples: {len(X)}")
        # Count distribution of the 10 classes
        unique, counts = np.unique(y, return_counts=True)
        print("[*] Class distribution:")
        for u, c in zip(unique, counts):
            print(f"    - Class {u}: {c} samples")
        
        # 1. Split the Test set first
        X_temp, X_test, y_temp, y_test = train_test_split(
            X, y, 
            test_size=self.test_size, 
            random_state=self.random_state,
            stratify=y
        )
        
        # 2. Split the Train and Validation sets from the remaining temporary set
        if self.val_size > 0:
            val_ratio_on_temp = self.val_size / (1.0 - self.test_size)
            X_train, X_val, y_train, y_val = train_test_split(
                X_temp, y_temp,
                test_size=val_ratio_on_temp,
                random_state=self.random_state,
                stratify=y_temp
            )
        else:
            X_train, y_train = X_temp, y_temp
            X_val, y_val = np.empty((0, X.shape[1])), np.empty((0,))
        
        # Convert to PyTorch Tensors
        X_train_tensor = torch.tensor(X_train, dtype=torch.float32)
        y_train_tensor = torch.tensor(y_train, dtype=torch.long) # shape (N,) for CrossEntropyLoss
        
        X_val_tensor = torch.tensor(X_val, dtype=torch.float32)
        y_val_tensor = torch.tensor(y_val, dtype=torch.long) if self.val_size > 0 else torch.empty((0,), dtype=torch.long)
        
        X_test_tensor = torch.tensor(X_test, dtype=torch.float32)
        y_test_tensor = torch.tensor(y_test, dtype=torch.long)   # shape (N,)
        
        print(f"[+] Data split sizes (Train/Val/Test):")
        print(f"    - X_train: {X_train_tensor.shape}, y_train: {y_train_tensor.shape}")
        if self.val_size > 0:
            print(f"    - X_val:   {X_val_tensor.shape}, y_val:   {y_val_tensor.shape}")
        print(f"    - X_test:  {X_test_tensor.shape}, y_test:  {y_test_tensor.shape}")
        
        return X_train_tensor, y_train_tensor, X_val_tensor, y_val_tensor, X_test_tensor, y_test_tensor

if __name__ == "__main__":
    # Quick test of the Preprocessing Pipeline
    base_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    data_file = os.path.join(base_dir, "dataset", "Data.csv")
    label_file = os.path.join(base_dir, "dataset", "Label.csv")
    
    if os.path.exists(data_file) and os.path.exists(label_file):
        preprocessor = CICUNSWPreprocessor(data_file, label_file)
        X_train, y_train, X_val, y_val, X_test, y_test = preprocessor.prepare_data()
        print("[*] Preprocessing check with Validation Set successful!")
    else:
        print("[!] Data files not found at specified paths.")
