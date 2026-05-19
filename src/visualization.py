"""
Visualization Module
Creates various plots for data analysis and model evaluation
"""

import matplotlib.pyplot as plt
import seaborn as sns
import pandas as pd
import numpy as np
from typing import List, Optional


class DataAnalyzer:
    """Class for comprehensive data analysis and visualization"""
    
    def __init__(self, df: pd.DataFrame):
        """
        Initialize DataAnalyzer with dataframe
        
        Parameters:
        -----------
        df : pd.DataFrame
            Input dataframe
        """
        self.df = df
        self.figsize = (12, 6)
        sns.set_palette("viridis")
        plt.style.use('seaborn-v0_8-darkgrid')
        
    def plot_churn_distribution(self, save_path: Optional[str] = None):
        """Plot churn distribution"""
        fig, axes = plt.subplots(1, 2, figsize=(14, 5))
        
        churn_counts = self.df['Churned'].value_counts()
        colors = plt.cm.viridis(np.linspace(0,1,len(churn_counts)))
        
        # Count plot
        axes[0].bar(['Not Churned', 'Churned'], churn_counts.values, color=colors, edgecolor='black')
        axes[0].set_title('Customer Churn Distribution', fontsize=14, fontweight='bold')
        axes[0].set_ylabel('Number of Customers')
        
        for i, v in enumerate(churn_counts.values):
            axes[0].text(i, v + 50, str(v), ha='center', fontweight='bold')
        
        # Pie chart
        axes[1].pie(churn_counts.values, labels=['Not Churned', 'Churned'], 
                   autopct='%1.1f%%', colors=colors, startangle=90, explode=(0.05, 0.05))
        axes[1].set_title('Churn Percentage', fontsize=14, fontweight='bold')
        
        plt.tight_layout()
        if save_path:
            plt.savefig(save_path, dpi=150, bbox_inches='tight')
        plt.show()
        
    def plot_clv_distribution(self, save_path: Optional[str] = None):
        """Plot CLV distribution"""
        fig, axes = plt.subplots(1, 2, figsize=(14, 5))
        
        churned = self.df[self.df['Churned'] == 1]['Lifetime_Value']
        not_churned = self.df[self.df['Churned'] == 0]['Lifetime_Value']
        colors = ['purple', 'yellow']
        
        # Histogram
        axes[0].hist(not_churned, bins=50, alpha=0.6, label='Not Churned', color=colors[0], density=True)
        axes[0].hist(churned, bins=50, alpha=0.6, label='Churned', color=colors[1], density=True)
        axes[0].set_title('CLV Distribution by Churn Status', fontsize=14, fontweight='bold')
        axes[0].set_xlabel('Customer Lifetime Value ($)')
        axes[0].set_ylabel('Density')
        axes[0].legend()
        
        # Box plot
        bp = axes[1].boxplot([not_churned.values, churned.values], labels=['Not Churned', 'Churned'],
                             patch_artist=True, boxprops=dict(linewidth=2), medianprops=dict(linewidth=2, color='red'))
        for patch, color in zip(bp['boxes'], colors):
            patch.set_facecolor(color)
            patch.set_alpha(0.7)
        axes[1].set_title('CLV Comparison', fontsize=14, fontweight='bold')
        axes[1].set_ylabel('Customer Lifetime Value ($)')
        
        plt.tight_layout()
        if save_path:
            plt.savefig(save_path, dpi=150, bbox_inches='tight')
        plt.show()
        
    def plot_correlation_heatmap(self, features: List[str], save_path: Optional[str] = None):
        """Plot correlation heatmap"""
        corr_matrix = self.df[features].corr()
        
        plt.figure(figsize=(12, 10))
        mask = np.triu(np.ones_like(corr_matrix, dtype=bool))
        sns.heatmap(corr_matrix, mask=mask, annot=True, fmt='.2f', cmap='plasma',
                   center=0, square=True, linewidths=0.5, cbar_kws={"shrink": 0.8})
        plt.title('Feature Correlation Matrix', fontsize=16, fontweight='bold')
        plt.xticks(rotation=45, ha='right')
        plt.yticks(rotation=0)
        plt.tight_layout()
        
        if save_path:
            plt.savefig(save_path, dpi=150, bbox_inches='tight')
        plt.show()
    def plot_top_clv_customers(self, save_path: Optional[str] = None):
        """Plot top CLV customers"""
        top_customers = self.df.nlargest(20, 'Lifetime_Value')[['Lifetime_Value', 'Churned', 'Country', 'City']]
        
        plt.figure(figsize=(12, 6))
        colors = ['purple' if x == 1 else 'orange' for x in top_customers['Churned']]
        bars = plt.bar(range(len(top_customers)), top_customers['Lifetime_Value'], color=colors, edgecolor='black')
        plt.title('Top 20 Customers by Lifetime Value', fontsize=16, fontweight='bold')
        plt.xlabel('Customer Index')
        plt.ylabel('Lifetime Value ($)')
        
        # Add legend
        from matplotlib.patches import Patch
        legend_elements = [Patch(facecolor='purple', label='Not Churned'),
                          Patch(facecolor='yellow', label='Churned')]
        plt.legend(handles=legend_elements, loc='upper right')
        
        plt.tight_layout()
        plt.savefig('top_clv_customers.png', dpi=150, bbox_inches='tight')
        plt.show()
        
    def plot_geographic_analysis(self, save_path: Optional[str] = None):
        """Plot geographic analysis"""
        country_clv = self.df.groupby('Country')['Lifetime_Value'].agg(['mean', 'count']).sort_values('mean', ascending=False)
        
        fig, axes = plt.subplots(1, 2, figsize=(14, 6))
        colors = plt.cm.viridis(np.linspace(0,1,len(country_clv)))
        
        # Average CLV by country
        axes[0].barh(country_clv.index[:10], country_clv['mean'].head(10), color=colors, edgecolor='black')
        axes[0].set_title('Average CLV by Country', fontsize=14, fontweight='bold')
        axes[0].set_xlabel('Average Lifetime Value ($)')
        
        # Customer count by country
        axes[1].pie(country_clv['count'].values, labels=country_clv.index, autopct='%1.1f%%', startangle=90,colors=colors)
        axes[1].set_title('Customer Distribution by Country', fontsize=14, fontweight='bold')
        
        plt.tight_layout()
        if save_path:
            plt.savefig(save_path, dpi=150, bbox_inches='tight')
        plt.show()

    def plot_feature_importance_clv(self, save_path: Optional[str] = None):
        """Plot feature importance for CLV"""
        # Calculate correlation with CLV
        numeric_cols = self.df.select_dtypes(include=['float64', 'int64']).columns
        clv_corr = self.df[numeric_cols].corr()['Lifetime_Value'].drop('Lifetime_Value').sort_values(ascending=False)
   
        plt.figure(figsize=(10, 8))
        colors = plt.cm.plasma(np.linspace(0,1,len(numeric_cols)))
        bars = plt.barh(range(len(clv_corr)), clv_corr.values, color=colors, edgecolor='black')
        plt.yticks(range(len(clv_corr)), clv_corr.index)
        plt.title('Feature Correlation with Customer Lifetime Value', fontsize=16, fontweight='bold')
        plt.xlabel('Correlation Coefficient')
        plt.axvline(x=0, color='black', linestyle='--', linewidth=1)
        
        # Add value labels
        for i, v in enumerate(clv_corr.values):
            plt.text(v + (0.02 if v >= 0 else -0.08), i, f'{v:.2f}', va='center')
        
        plt.tight_layout()
        plt.savefig('feature_importance_clv.png', dpi=150, bbox_inches='tight')
        plt.show()
        
    def plot_model_comparison(self, results_clv: dict, results_churn: dict, save_path: Optional[str] = None):
        """Plot model comparison results"""
        fig, axes = plt.subplots(1, 2, figsize=(14, 5))
        
        # CLV models comparison
        models = list(results_clv.keys())
        r2_scores = [results_clv[m]['R2'] for m in models]
        
        x = np.arange(len(models))
        width = 0.6
        
        axes[0].bar(x, r2_scores, width, label='R² Score', color="#30005E", edgecolor='black')
        axes[0].set_ylabel('R² Score')
        axes[0].set_title('CLV Models - R² Score Comparison', fontsize=12, fontweight='bold')
        axes[0].set_xticks(x)
        axes[0].set_xticklabels(models, rotation=15)
        
        # Add value labels
        for i, v in enumerate(r2_scores):
            axes[0].text(i, v + 0.01, f'{v:.3f}', ha='center', fontweight='bold')
        
        # Churn models comparison
        churn_models = list(results_churn.keys())
        accuracy = [results_churn[m]['Accuracy'] for m in churn_models]
        auc = [results_churn[m]['AUC-ROC'] for m in churn_models]
        
        x2 = np.arange(len(churn_models))
        axes[1].bar(x2 - width/4, accuracy, width/2, label='Accuracy', color="#740074", edgecolor='black')
        axes[1].bar(x2 + width/4, auc, width/2, label='AUC-ROC', color="#eaff2c", edgecolor='black')
        axes[1].set_ylabel('Score')
        axes[1].set_title('Churn Models - Performance Comparison', fontsize=12, fontweight='bold')
        axes[1].set_xticks(x2)
        axes[1].set_xticklabels(churn_models, rotation=15)
        axes[1].legend()
        
        plt.tight_layout()
        if save_path:
            plt.savefig(save_path, dpi=150, bbox_inches='tight')
        plt.show()
        
    def plot_actual_vs_predicted(self, y_true: np.ndarray, y_pred: np.ndarray, model_name: str, 
                                  r2_score: float, save_path: Optional[str] = None):
        """Plot actual vs predicted values"""
        plt.figure(figsize=(10, 8))
        plt.scatter(y_true, y_pred, alpha=0.5, c='#3498db', edgecolors='black', linewidth=0.5)
        
        min_val = min(y_true.min(), y_pred.min())
        max_val = max(y_true.max(), y_pred.max())
        plt.plot([min_val, max_val], [min_val, max_val], 'r--', linewidth=2, label='Perfect Prediction')
        
        plt.xlabel('Actual CLV ($)', fontsize=12)
        plt.ylabel('Predicted CLV ($)', fontsize=12)
        plt.title(f'Actual vs Predicted CLV - {model_name}\nR² = {r2_score:.4f}', fontsize=14, fontweight='bold')
        plt.legend()
        plt.grid(True, alpha=0.3)
        
        plt.tight_layout()
        if save_path:
            plt.savefig(save_path, dpi=150, bbox_inches='tight')
        plt.show()