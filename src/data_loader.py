"""
Data loader module for IBM Telco Customer Churn dataset.
"""

import os
import urllib.request
import pandas as pd

from src.config import DATA_URL, RAW_DATA_PATH

DEFAULT_DATA_PATH = str(RAW_DATA_PATH)

def download_dataset(url: str = DATA_URL, target_path: str = DEFAULT_DATA_PATH) -> str:
    """
    Downloads the dataset from the URL if it does not already exist locally.
    """
    parent_dir = os.path.dirname(target_path)
    if parent_dir:
        os.makedirs(parent_dir, exist_ok=True)
    if not os.path.exists(target_path):
        print(f"Downloading dataset from {url}...")
        urllib.request.urlretrieve(url, target_path)
        print(f"Dataset saved to {target_path}")
    else:
        print(f"Dataset already exists at {target_path}")
    return target_path

def load_raw_data(data_path: str = DEFAULT_DATA_PATH) -> pd.DataFrame:
    """
    Loads raw CSV dataset into a Pandas DataFrame.
    """
    data_path = download_dataset(target_path=data_path)
    return pd.read_csv(data_path)

if __name__ == "__main__":
    df = load_raw_data()
    print(f"Loaded DataFrame with shape: {df.shape}")
