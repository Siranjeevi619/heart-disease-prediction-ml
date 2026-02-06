import pandas as pd
import numpy as np
import os

def fetch_heart_disease_data():
    """
    Fetches the Heart Disease dataset (Cleveland database) from the UCI Machine Learning Repository.
    """
    url = "https://archive.ics.uci.edu/ml/machine-learning-databases/heart-disease/processed.cleveland.data"
    
    # Column names as per UCI documentation
    columns = [
        "age", "sex", "cp", "trestbps", "chol", "fbs", "restecg", 
        "thalach", "exang", "oldpeak", "slope", "ca", "thal", "target"
    ]
    
    print(f"Downloading data from {url}...")
    
    try:
        # Read directly into pandas
        df = pd.read_csv(url, header=None, names=columns, na_values="?")
        
        # Save raw data
        os.makedirs("data", exist_ok=True)
        raw_path = "data/heart_raw.csv"
        df.to_csv(raw_path, index=False)
        print(f"Raw data saved to {raw_path}")
        
        # Basic Cleanup for convenience (handling '?' which are now NaNs)
        print("Dataset info:")
        print(df.info())
        print("\nMissing values:")
        print(df.isnull().sum())
        
        # Drop rows with missing values (small number in this dataset)
        df_clean = df.dropna()
        
        # The 'target' field in Cleveland data is 0=no disease, 1,2,3,4=disease.
        # We usually convert this to binary: 0 vs 1 (presence)
        df_clean['target'] = df_clean['target'].apply(lambda x: 1 if x > 0 else 0)
        
        clean_path = "data/heart_clean.csv"
        df_clean.to_csv(clean_path, index=False)
        print(f"\nProcessed data saved to {clean_path}")
        print(f"Final shape: {df_clean.shape}")
        
        return df_clean
        
    except Exception as e:
        print(f"Error downloading or processing data: {e}")
        return None

if __name__ == "__main__":
    fetch_heart_disease_data()
