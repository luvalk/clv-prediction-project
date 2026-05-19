"""
Model Training Module
Trains and evaluates multiple models for CLV and churn prediction
"""

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.linear_model import LinearRegression, LogisticRegression
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.metrics import (
    mean_absolute_error, mean_squared_error, r2_score,
    accuracy_score, precision_score, recall_score, f1_score, roc_auc_score
)
from sklearn.preprocessing import StandardScaler
import joblib
from typing import Dict, Tuple, Any
import warnings
warnings.filterwarnings('ignore')


class CLVPredictor:
    """Class for CLV prediction and churn classification"""
    
    def __init__(self, X: np.ndarray, y: np.ndarray, clv: np.ndarray):
        """
        Initialize CLVPredictor
        
        Parameters:
        -----------
        X : np.ndarray
            Feature matrix
        y : np.ndarray
            Churn labels
        clv : np.ndarray
            CLV values
        """
        self.X = X
        self.y = y
        self.clv = clv
        self.models_clv = {}
        self.models_churn = {}
        self.results_clv = {}
        self.results_churn = {}
        self.scaler = StandardScaler()
        
    def split_data(self, test_size: float = 0.2, random_state: int = 42):
        """Split data for training and testing"""
        self.X_train, self.X_test, self.y_train, self.y_test, self.clv_train, self.clv_test = train_test_split(
            self.X, self.y, self.clv, test_size=test_size, random_state=random_state, stratify=self.y
        )
        
        # Scale features
        self.X_train_scaled = self.scaler.fit_transform(self.X_train)
        self.X_test_scaled = self.scaler.transform(self.X_test)
        
        print(f"Training set size: {len(self.X_train)}")
        print(f"Test set size: {len(self.X_test)}")
        
        return self
    
    def train_clv_models(self):
        """Train multiple models for CLV prediction (regression)"""
        print("\n" + "=" * 60)
        print("TRAINING CLV PREDICTION MODELS")
        print("=" * 60)
        
        models = {
            'Linear Regression': LinearRegression(),
            'Random Forest': RandomForestRegressor(n_estimators=100, random_state=42, n_jobs=-1),
            'Gradient Boosting': GradientBoostingRegressor(n_estimators=100, random_state=42)
        }
        
        for name, model in models.items():
            print(f"\nTraining {name}...")
            model.fit(self.X_train_scaled, self.clv_train)
            predictions = model.predict(self.X_test_scaled)
            
            mae = mean_absolute_error(self.clv_test, predictions)
            mse = mean_squared_error(self.clv_test, predictions)
            rmse = np.sqrt(mse)
            r2 = r2_score(self.clv_test, predictions)
            
            # Cross-validation score
            cv_scores = cross_val_score(model, self.X_train_scaled, self.clv_train, 
                                        cv=5, scoring='r2')
            
            self.models_clv[name] = model
            self.results_clv[name] = {
                'MAE': mae,
                'MSE': mse,
                'RMSE': rmse,
                'R2': r2,
                'CV_Mean': cv_scores.mean(),
                'CV_Std': cv_scores.std(),
                'Predictions': predictions
            }
            
            print(f"  MAE: ${mae:,.2f}")
            print(f"  RMSE: ${rmse:,.2f}")
            print(f"  R² Score: {r2:.4f}")
            print(f"  CV R²: {cv_scores.mean():.4f} (+/- {cv_scores.std():.4f})")
            
        return self
    
    def train_churn_models(self):
        """Train multiple models for churn prediction (classification)"""
        print("\n" + "=" * 60)
        print("TRAINING CHURN PREDICTION MODELS")
        print("=" * 60)
        
        models = {
            'Logistic Regression': LogisticRegression(random_state=42, max_iter=1000),
            'Random Forest': RandomForestClassifier(n_estimators=100, random_state=42, n_jobs=-1),
            'Gradient Boosting': GradientBoostingClassifier(n_estimators=100, random_state=42)
        }
        
        for name, model in models.items():
            print(f"\nTraining {name}...")
            model.fit(self.X_train_scaled, self.y_train)
            predictions = model.predict(self.X_test_scaled)
            proba = model.predict_proba(self.X_test_scaled)[:, 1]
            
            accuracy = accuracy_score(self.y_test, predictions)
            precision = precision_score(self.y_test, predictions)
            recall = recall_score(self.y_test, predictions)
            f1 = f1_score(self.y_test, predictions)
            auc = roc_auc_score(self.y_test, proba)
            
            # Cross-validation score
            cv_scores = cross_val_score(model, self.X_train_scaled, self.y_train, 
                                        cv=5, scoring='roc_auc')
            
            self.models_churn[name] = model
            self.results_churn[name] = {
                'Accuracy': accuracy,
                'Precision': precision,
                'Recall': recall,
                'F1 Score': f1,
                'AUC-ROC': auc,
                'CV_Mean': cv_scores.mean(),
                'CV_Std': cv_scores.std(),
                'Predictions': predictions,
                'Probabilities': proba
            }
            
            print(f"  Accuracy: {accuracy:.4f}")
            print(f"  Precision: {precision:.4f}")
            print(f"  Recall: {recall:.4f}")
            print(f"  F1 Score: {f1:.4f}")
            print(f"  AUC-ROC: {auc:.4f}")
            print(f"  CV AUC: {cv_scores.mean():.4f} (+/- {cv_scores.std():.4f})")
            
        return self
    
    def get_best_models(self) -> Tuple[Any, Any]:
        """Get the best performing models"""
        best_clv = max(self.results_clv, key=lambda x: self.results_clv[x]['R2'])
        best_churn = max(self.results_churn, key=lambda x: self.results_churn[x]['AUC-ROC'])
        return self.models_clv[best_clv], self.models_churn[best_churn]
    
    def get_feature_importance(self, feature_names: list) -> pd.DataFrame:
        """
        Extract feature importance from Random Forest models
        
        Parameters:
        -----------
        feature_names : list
            List of feature names
            
        Returns:
        --------
        pd.DataFrame
            Feature importance dataframe
        """
        importance_df = pd.DataFrame({'Feature': feature_names})
        
        if 'Random Forest' in self.models_clv:
            importance_df['CLV_Importance'] = self.models_clv['Random Forest'].feature_importances_
            
        if 'Random Forest' in self.models_churn:
            importance_df['Churn_Importance'] = self.models_churn['Random Forest'].feature_importances_
            
        importance_df = importance_df.sort_values('CLV_Importance', ascending=False)
        return importance_df
    
    def predict_clv(self, X_new: np.ndarray) -> np.ndarray:
        """Predict CLV for new data using best model"""
        best_model = self.get_best_models()[0]
        X_new_scaled = self.scaler.transform(X_new)
        return best_model.predict(X_new_scaled)
    
    def predict_churn(self, X_new: np.ndarray) -> np.ndarray:
        """Predict churn probability for new data using best model"""
        best_model = self.get_best_models()[1]
        X_new_scaled = self.scaler.transform(X_new)
        return best_model.predict_proba(X_new_scaled)[:, 1]


def save_model(model: Any, filepath: str):
    """Save model to file"""
    joblib.dump(model, filepath)
    print(f"Model saved to {filepath}")


def load_model(filepath: str) -> Any:
    """Load model from file"""
    return joblib.load(filepath)