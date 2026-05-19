"""
CLV Prediction Project - Source Code
"""

__version__ = "1.0.0"
__author__ = "Kennedy Aineah"

from .data_cleaning import DataCleaner
from .feature_engineering import FeatureEngineer
from .model_training import CLVPredictor
from .visualization import DataAnalyzer
from .utils import load_data, save_model, load_model

__all__ = [
    'DataCleaner',
    'FeatureEngineer', 
    'CLVPredictor',
    'DataAnalyzer',
    'load_data',
    'save_model',
    'load_model'
]