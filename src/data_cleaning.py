"""
Data Cleaning Module
Handles missing values, outliers, and data type conversions
"""

import pandas as pd
import numpy as np
from typing import Tuple


class DataCleaner:
    """Class to handle data cleaning operations"""
    
    def __init__(self, df: pd.DataFrame):
        """
        Initialize DataCleaner with dataframe
        
        Parameters:
        -----------
        df : pd.DataFrame
            Input dataframe to clean
        """
        self.df = df.copy()
        
    def convert_numeric_columns(self):
        """Convert object columns to numeric where possible"""
        for col in self.df.columns:
            if self.df[col].dtype == 'object':
                try:
                    self.df[col] = pd.to_numeric(self.df[col])
                except (ValueError, TypeError):
                    pass
        return self
    
    def handle_missing_values(self):
        """Handle missing values appropriately for each column type"""
        for col in self.df.columns:
            missing_pct = self.df[col].isnull().sum() / len(self.df) * 100
            
            if missing_pct > 50:
                # Drop columns with >50% missing
                self.df.drop(columns=[col], inplace=True)
            elif self.df[col].dtype in ['float64', 'int64']:
                # Numeric columns - fill with median
                self.df[col].fillna(self.df[col].median(), inplace=True)
            else:
                # Categorical columns - fill with mode
                mode_val = self.df[col].mode()
                if len(mode_val) > 0:
                    self.df[col].fillna(mode_val[0], inplace=True)
                else:
                    self.df[col].fillna('Unknown', inplace=True)
        return self
    
    def remove_outliers(self, method: str = 'iqr', threshold: float = 1.5):
        """
        Remove or cap outliers
        
        Parameters:
        -----------
        method : str
            Method to handle outliers ('iqr' or 'percentile')
        threshold : float
            IQR multiplier or percentile threshold
        """
        numeric_cols = self.df.select_dtypes(include=['float64', 'int64']).columns
        
        for col in numeric_cols:
            if method == 'iqr':
                Q1 = self.df[col].quantile(0.25)
                Q3 = self.df[col].quantile(0.75)
                IQR = Q3 - Q1
                lower_bound = Q1 - threshold * IQR
                upper_bound = Q3 + threshold * IQR
            else:  # percentile method
                lower_bound = self.df[col].quantile(threshold / 100)
                upper_bound = self.df[col].quantile(1 - threshold / 100)
            
            # Cap outliers instead of removing
            self.df[col] = self.df[col].clip(lower_bound, upper_bound)
        
        return self
    
    def clean_data(self, verbose: bool = True) -> pd.DataFrame:
        """
        Execute all cleaning steps
        
        Parameters:
        -----------
        verbose : bool
            Print progress information
            
        Returns:
        --------
        pd.DataFrame
            Cleaned dataframe
        """
        if verbose:
            print("_" * 60)
            print("STARTING DATA CLEANING")
            print("_" * 60)
            print(f"Initial shape: {self.df.shape}")
            print(f"Initial missing values: {self.df.isnull().sum().sum()}")
        
        self.convert_numeric_columns()
        self.handle_missing_values()
        self.remove_outliers()
        
        # Remove duplicate rows
        self.df.drop_duplicates(inplace=True)
        
        if verbose:
            print(f"Final shape: {self.df.shape}")
            print(f"Final missing values: {self.df.isnull().sum().sum()}")
            print("_" * 60)
        
        return self.df


def validate_data(df: pd.DataFrame) -> dict:
    """
    Validate data quality and return summary statistics
    
    Parameters:
    -----------
    df : pd.DataFrame
        Dataframe to validate
        
    Returns:
    --------
    dict
        Validation summary
    """
    validation_summary = {
        'shape': df.shape,
        'missing_values': df.isnull().sum().sum(),
        'duplicate_rows': df.duplicated().sum(),
        'numeric_columns': len(df.select_dtypes(include=['float64', 'int64']).columns),
        'categorical_columns': len(df.select_dtypes(include=['object']).columns),
        'memory_usage_mb': df.memory_usage(deep=True).sum() / 1024 / 1024
    }
    
    return validation_summary