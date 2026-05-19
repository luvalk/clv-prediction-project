"""
Utility Functions Module
Helper functions for data loading, saving, and other utilities
"""

import pandas as pd
import numpy as np
import joblib
import os
from typing import Any, Optional


def load_data(filepath: str) -> pd.DataFrame:
    """
    Load data from CSV file
    
    Parameters:
    -----------
    filepath : str
        Path to CSV file
        
    Returns:
    --------
    pd.DataFrame
        Loaded dataframe
    """
    if not os.path.exists(filepath):
        raise FileNotFoundError(f"File not found: {filepath}")
    
    df = pd.read_csv(filepath)
    print(f"Loaded {len(df)} rows and {len(df.columns)} columns from {filepath}")
    return df


def save_model(model: Any, filepath: str):
    """
    Save model to file using joblib
    
    Parameters:
    -----------
    model : Any
        Trained model object
    filepath : str
        Path to save the model
    """
    os.makedirs(os.path.dirname(filepath), exist_ok=True)
    joblib.dump(model, filepath)
    print(f"Model saved to {filepath}")


def load_model(filepath: str) -> Any:
    """
    Load model from file
    
    Parameters:
    -----------
    filepath : str
        Path to model file
        
    Returns:
    --------
    Any
        Loaded model object
    """
    if not os.path.exists(filepath):
        raise FileNotFoundError(f"Model file not found: {filepath}")
    
    model = joblib.load(filepath)
    print(f"Model loaded from {filepath}")
    return model


def create_directory(path: str):
    """Create directory if it doesn't exist"""
    os.makedirs(path, exist_ok=True)


def get_project_root() -> str:
    """Get project root directory"""
    return os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def set_seed(seed: int = 42):
    """Set random seed for reproducibility"""
    np.random.seed(seed)
    import random
    random.seed(seed)