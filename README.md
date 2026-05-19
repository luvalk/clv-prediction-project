# 💰 Customer Lifetime Value (CLV) Prediction Project

[![Python 3.8+](https://img.shields.io/badge/python-3.8+-blue.svg)](https://www.python.org/downloads/)
[![Streamlit](https://img.shields.io/badge/Streamlit-FF4B4B?style=flat&logo=Streamlit&logoColor=white)](https://streamlit.io)
[![scikit-learn](https://img.shields.io/badge/scikit--learn-F7931E?style=flat&logo=scikit-learn&logoColor=white)](https://scikit-learn.org)
[![License](https://img.shields.io/badge/license-MIT-green.svg)](LICENSE)

## 📊 Project Overview

This project provides a comprehensive solution for predicting Customer Lifetime Value (CLV) and customer churn using machine learning. It includes data cleaning, feature engineering, model training, and an interactive dashboard for real-time insights.

### 🎯 Key Features

- **Data Processing**: Automated cleaning, outlier handling, and missing value imputation
- **Feature Engineering**: Creation of 15+ advanced features including RFM metrics
- **Multiple ML Models**: 
  - CLV Regression (Linear, Random Forest, Gradient Boosting)
  - Churn Classification (Random Forest, Gradient Boosting)
- **Interactive Dashboard**: Real-time analytics with filtering capabilities
- **Geographic Analysis**: Country and city-level performance metrics

### 📈 Model Performance

| Model Type | Best Model | Performance Metric | Score |
|------------|------------|-------------------|-------|
| CLV Prediction | Random Forest Regressor | R² Score | 0.9997 |
| Churn Prediction | Gradient Boosting Classifier | AUC-ROC | 0.8889 |

###  Tech Stack

- **Language**: Python 3.8+
- **Data Processing**: Pandas, NumPy
- **Visualization**: Matplotlib, Seaborn, Plotly
- **Machine Learning**: scikit-learn
- **Dashboard**: Streamlit

##  Quick Start

### Installation


# Clone the repository
git clone https://github.com/luvalk/clv-prediction-project.git
cd clv-prediction-project

# Install dependencies
pip install -r requirements.txt

Run Analysis

# Run full analysis pipeline
python scripts/run_analysis.py

# Train models
python scripts/train_models.py

# Launch dashboard
streamlit run app/clv_dashboards.py
📁 Project Structure

clv-prediction-project/
├── data/                  # Dataset directory
├── notebooks/            # Jupyter notebooks for EDA
├── src/                  # Source code modules
├── models/               # Saved model files
├── reports/              # Generated reports and figures
├── app/                  # Streamlit dashboard
├── scripts/              # Execution scripts
└── requirements.txt      # Dependencies
📊 Dashboard Features
Overview: Key metrics and high-level insights

CLV Analysis: Deep dive into lifetime value metrics

Churn Analysis: Risk factor identification

Geographic Analysis: Country and city performance

Custom Analysis: Interactive feature exploration

📈 Key Insights
Top CLV Drivers: Total Purchases, Average Order Value, Membership Years

Churn Indicators: Days since last purchase, cart abandonment rate

Geographic Patterns: USA dominates in volume, Australia in average CLV

Customer Segments: "Very High" CLV segment shows <10% churn rate

🤝 Contributing
Contributions are welcome! Please feel free to submit a Pull Request.

📝 License
This project is licensed under the MIT License - see the LICENSE file for details.

👥 Authors
Kennedy Aineah - Initial work

🙏 Acknowledgments
Dataset source: E-commerce Customer Churn Dataset

Inspired by RFM analysis and CLV prediction techniques

📧 Contact
For any queries, please reach out to: Kennedyaineah26@gmail.com