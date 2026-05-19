"""
Load models from Google Drive (after downloading)
Run: python scripts/load_drive_models.py
"""

import os
import joblib
import pickle
import numpy as np
import pandas as pd

class DriveModelLoader:
    """Load models downloaded from Google Drive"""
    
    def __init__(self, models_dir="models"):
        self.models_dir = models_dir
        self.models = {}
        
    def check_models_exist(self):
        """Check if all required model files exist"""
        
        required = ['best_clv_model.pkl', 'best_churn_model.pkl', 
                   'scaler.pkl']
        
        missing = []
        for f in required:
            if not os.path.exists(os.path.join(self.models_dir, f)):
                missing.append(f)
        
        if missing:
            print(f"❌ Missing files: {missing}")
            print("Run download_from_drive.py first to download models")
            return False
        
        return True
    
    def load_all_models(self):
        """Load all models into memory"""
        
        if not self.check_models_exist():
            return None
        
        print("🔄 Loading models from Google Drive...")
        
        # Load CLV model
        self.models['clv'] = joblib.load(
            os.path.join(self.models_dir, 'best_clv_model.pkl')
        )
        print("✅ CLV model loaded")
        
        # Load Churn model
        self.models['churn'] = joblib.load(
            os.path.join(self.models_dir, 'best_churn_model.pkl')
        )
        print("✅ Churn model loaded")
        
        # Load Scaler
        self.models['scaler'] = joblib.load(
            os.path.join(self.models_dir, 'scaler.pkl')
        )
        print("✅ Scaler loaded")
        
        # Load Feature columns
        with open(os.path.join(self.models_dir, 'feature_columns.pkl'), 'rb') as f:
            self.models['features'] = pickle.load(f)
        print(f"✅ {len(self.models['features'])} features loaded")
        
        return self.models
    
    def predict_clv(self, X):
        """Predict CLV for new customers"""
        
        if 'clv' not in self.models:
            self.load_all_models()
        
        # Scale features
        X_scaled = self.models['scaler'].transform(X)
        
        # Predict
        predictions = self.models['clv'].predict(X_scaled)
        
        return predictions
    
    def predict_churn(self, X):
        """Predict churn probability"""
        
        if 'churn' not in self.models:
            self.load_all_models()
        
        # Scale features
        X_scaled = self.models['scaler'].transform(X)
        
        # Predict probabilities
        probabilities = self.models['churn'].predict_proba(X_scaled)[:, 1]
        
        return probabilities
    
    def predict_both(self, X):
        """Predict both CLV and churn probability"""
        
        clv_pred = self.predict_clv(X)
        churn_proba = self.predict_churn(X)
        
        return clv_pred, churn_proba


# Simple function for quick predictions
def quick_predict(features_df):
    """
    Quick prediction function
    
    Args:
        features_df: DataFrame with customer features
        
    Returns:
        tuple: (clv_predictions, churn_probabilities)
    """
    loader = DriveModelLoader()
    return loader.predict_both(features_df)


if __name__ == "__main__":
    # Test the loader
    loader = DriveModelLoader()
    models = loader.load_all_models()
    
    if models:
        print("\n" + "_"*60)
        print("✅ MODELS LOADED SUCCESSFULLY!")
        print("_"*60)
