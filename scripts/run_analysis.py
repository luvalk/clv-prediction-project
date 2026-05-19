"""
Complete Analysis Pipeline Runner

"""

import sys
import os

# Add parent directory to path
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import pandas as pd
import numpy as np
from src.data_cleaning import DataCleaner, validate_data
from src.feature_engineering import FeatureEngineer, split_features_target
from src.model_training import CLVPredictor
from src.visualization import DataAnalyzer
from src.utils import load_data, create_directory, set_seed

# Set random seed
set_seed(42)

# Create directories
create_directory('reports/figures')
create_directory('models')

def main():
    print("-" * 80)
    print("CUSTOMER LIFETIME VALUE PREDICTION - COMPLETE ANALYSIS")
    print("-" * 80)
    
    # 1. Load data
    print("\n___[1] Loading data___")
    df = load_data('data/ecommerce_customer_churn_dataset.csv')
    
    # 2. Data cleaning
    print("\n___[2] Cleaning data__")
    cleaner = DataCleaner(df)
    df_clean = cleaner.clean_data()
    
    # Validate data
    validation = validate_data(df_clean)
    print(f"\nData validation summary:")
    for key, value in validation.items():
        print(f"  {key}: {value}")
    
    # 3. Exploratory Data Analysis
    print("\n___[3] Performing exploratory data analysis___")
    analyzer = DataAnalyzer(df_clean)
    
    # Generate plots
    analyzer.plot_churn_distribution(save_path='reports/figures/churn_distribution.png')
    analyzer.plot_clv_distribution(save_path='reports/figures/clv_distribution.png')
    analyzer.plot_geographic_analysis(save_path='reports/figures/geographic_analysis.png')
    
    # 4. Feature engineering
    print("\n___[4] Engineering features_____")
    engineer = FeatureEngineer(df_clean)
    df_featured = engineer.engineer_all_features()
    
    # 5. Prepare data for modeling
    print("\n____[5] Preparing data for modeling____")
    feature_cols = engineer.get_feature_columns()
    X, y, clv = split_features_target(df_featured, feature_cols)
    
    print(f"Features shape: {X.shape}")
    print(f"Target shape: {y.shape}")
    print(f"CLV shape: {clv.shape}")
    
    # 6. Train models
    print("\n____[6] Training models_____")
    predictor = CLVPredictor(X.values, y.values, clv.values)
    predictor.split_data(test_size=0.2, random_state=42)
    predictor.train_clv_models()
    predictor.train_churn_models()
    
    # 7. Get feature importance
    print("\n____[7] Analyzing feature importance____")
    importance_df = predictor.get_feature_importance(feature_cols)
    print("\nTop 10 features for CLV prediction:")
    print(importance_df[['Feature', 'CLV_Importance']].head(10).to_string(index=False))
    
    # 8. Visualize model results
    print("\n____[8] Visualizing model results_____")
    analyzer.plot_model_comparison(predictor.results_clv, predictor.results_churn, 
                                   save_path='reports/figures/model_comparison.png')
    
    # Plot actual vs predicted for best model
    best_clv_model = max(predictor.results_clv, key=lambda x: predictor.results_clv[x]['R2'])
    best_r2 = predictor.results_clv[best_clv_model]['R2']
    best_preds = predictor.results_clv[best_clv_model]['Predictions']
    
    analyzer.plot_actual_vs_predicted(predictor.clv_test, best_preds, best_clv_model, best_r2,
                                      save_path='reports/figures/actual_vs_predicted.png')
    
    # 9. Save models
    print("\n____[9] Saving models____")
    best_clv_model_obj, best_churn_model_obj = predictor.get_best_models()
    
    from src.utils import save_model
    save_model(best_clv_model_obj, 'models/best_clv_model.joblib')
    save_model(best_churn_model_obj, 'models/best_churn_model.joblib')
    save_model(predictor.scaler, 'models/scaler.joblib')
    
    # 10. Final summary
    print("\n" + "-" * 80)
    print("ANALYSIS COMPLETE - SUMMARY")
    print("_" * 80)
    
    print(f"\nBest CLV Model: {best_clv_model}")
    print(f"  R² Score: {best_r2:.4f}")
    print(f"  RMSE: ${predictor.results_clv[best_clv_model]['RMSE']:,.2f}")
    
    best_churn_model = max(predictor.results_churn, key=lambda x: predictor.results_churn[x]['AUC-ROC'])
    best_auc = predictor.results_churn[best_churn_model]['AUC-ROC']
    print(f"\nBest Churn Model: {best_churn_model}")
    print(f"  AUC-ROC: {best_auc:.4f}")
    print(f"  Accuracy: {predictor.results_churn[best_churn_model]['Accuracy']:.4f}")
    
    print("\nOutput files generated:")
    print("  - models/best_clv_model.joblib")
    print("  - models/best_churn_model.joblib")
    print("  - models/scaler.joblib")
    print("  - reports/figures/*.png")
    
    return predictor, df_featured


if __name__ == "__main__":
    predictor, df_featured = main()