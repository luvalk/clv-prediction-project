
"""
Feature Engineering Module
Creates advanced features for CLV and churn prediction
"""

import pandas as pd
import numpy as np
from sklearn.preprocessing import StandardScaler, LabelEncoder
from typing import Tuple, List


class FeatureEngineer:
    """Class for feature engineering and preprocessing"""
    
    def __init__(self, df: pd.DataFrame):
        """
        Initialize FeatureEngineer with dataframe
        
        Parameters:
        -----------
        df : pd.DataFrame
            Input dataframe
        """
        self.df = df.copy()
        self.label_encoders = {}
        self.scaler = StandardScaler()
        
    def create_rfm_features(self):
        """Create RFM (Recency, Frequency, Monetary) features"""
        # Recency features
        self.df['Recency_Score'] = 1 / (self.df['Days_Since_Last_Purchase'] + 1)
        self.df['Recency_Log'] = np.log1p(self.df['Days_Since_Last_Purchase'])
        
        # Frequency features
        self.df['Frequency_Score'] = self.df['Login_Frequency'] * self.df['Total_Purchases']
        self.df['Purchase_Frequency'] = self.df['Total_Purchases'] / (self.df['Membership_Years'] + 0.5)
        
        # Monetary features
        self.df['Avg_Purchase_Value'] = self.df['Lifetime_Value'] / (self.df['Total_Purchases'] + 1)
        self.df['Order_Value_Ratio'] = self.df['Average_Order_Value'] / (self.df['Lifetime_Value'] + 1)
        
        return self
    
    def create_engagement_features(self):
        """Create customer engagement metrics"""
        # Engagement score
        self.df['Engagement_Score'] = (
            self.df['Login_Frequency'] * 
            self.df['Session_Duration_Avg'] * 
            self.df['Pages_Per_Session']
        ) / 1000
        
        # Risk metrics
        self.df['Cart_Abandonment_Risk'] = self.df['Cart_Abandonment_Rate'] / 100
        self.df['Customer_Service_Ratio'] = self.df['Customer_Service_Calls'] / (self.df['Total_Purchases'] + 1)
        
        # Product interaction
        self.df['Product_Interaction'] = (
            self.df['Wishlist_Items'] * self.df['Product_Reviews_Written']
        )
        
        return self
    
    def create_temporal_features(self):
        """Create time-based features"""
        # Signup quarter encoding
        if 'Signup_Quarter' in self.df.columns:
            quarter_map = {'Q1': 1, 'Q2': 2, 'Q3': 3, 'Q4': 4}
            self.df['Signup_Quarter_Num'] = self.df['Signup_Quarter'].map(quarter_map).fillna(0)
        
        # Membership tenure
        self.df['Tenure_Years'] = self.df['Membership_Years']
        
        return self
    
    def create_clv_segments(self):
        """Create CLV-based customer segments"""
        self.df['CLV_Segment'] = pd.qcut(
            self.df['Lifetime_Value'], 
            q=4, 
            labels=['Low', 'Medium', 'High', 'Very High']
        )
        return self
    
    def encode_categorical(self):
        """Encode categorical variables"""
        categorical_cols = ['Country', 'Gender']
        
        for col in categorical_cols:
            if col in self.df.columns:
                le = LabelEncoder()
                self.df[col + '_Encoded'] = le.fit_transform(self.df[col].astype(str))
                self.label_encoders[col] = le
                
        return self
    
    def get_feature_columns(self) -> List[str]:
        """Get list of all feature columns for modeling"""
        feature_cols = [
            'Membership_Years', 'Login_Frequency', 'Session_Duration_Avg',
            'Pages_Per_Session', 'Cart_Abandonment_Rate', 'Wishlist_Items',
            'Total_Purchases', 'Average_Order_Value', 'Days_Since_Last_Purchase',
            'Discount_Usage_Rate', 'Returns_Rate', 'Email_Open_Rate',
            'Customer_Service_Calls', 'Product_Reviews_Written',
            'Social_Media_Engagement_Score', 'Mobile_App_Usage',
            'Payment_Method_Diversity', 'Credit_Balance',
            'Recency_Score', 'Recency_Log', 'Frequency_Score',
            'Purchase_Frequency', 'Avg_Purchase_Value', 'Engagement_Score',
            'Cart_Abandonment_Risk', 'Customer_Service_Ratio',
            'Product_Interaction', 'Tenure_Years'
        ]
        
        # Add encoded columns if they exist
        if 'Country_Encoded' in self.df.columns:
            feature_cols.append('Country_Encoded')
        if 'Gender_Encoded' in self.df.columns:
            feature_cols.append('Gender_Encoded')
        if 'Signup_Quarter_Num' in self.df.columns:
            feature_cols.append('Signup_Quarter_Num')
            
        # Filter to only existing columns
        return [col for col in feature_cols if col in self.df.columns]
    
    def engineer_all_features(self, verbose: bool = True) -> pd.DataFrame:
        """
        Execute all feature engineering steps
        
        Parameters:
        -----------
        verbose : bool
            Print progress information
            
        Returns:
        --------
        pd.DataFrame
            Dataframe with engineered features
        """
        if verbose:
            
            
            
            print(f"Initial shape: {self.df.shape}")
        
        self.create_rfm_features()
        self.create_engagement_features()
        self.create_temporal_features()
        self.create_clv_segments()
        self.encode_categorical()
        
        if verbose:
            print(f"Final shape: {self.df.shape}")
            print(f"New features created: {len(self.get_feature_columns())}")
            print("-" * 60)
        
        return self.df



def split_features_target(df: pd.DataFrame, feature_cols: List[str]) -> Tuple:
    """
    Split dataframe into features and target variables
    
    Parameters:
    -----------
    df : pd.DataFrame
        Input dataframe
    feature_cols : List[str]
        List of feature column names
        
    Returns:
    --------
    Tuple
        (X_features, y_churn, clv_values)
    """
    X = df[feature_cols]
    y = df['Churned']
    clv = df['Lifetime_Value']

    #Handles infinity values
    X = X.replace([np.inf, -np.inf], np.nan).fillna(X.median())
    X = X.clip(-1e10, 1e10)  # Cap extreme values
    
    return X, y, clv

