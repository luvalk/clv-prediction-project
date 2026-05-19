# Save this as 'clv_dashboard.py' to run with Streamlit

"""
CLV Prediction Dashboard - Streamlit Application
Run with: streamlit run clv_dashboard.py
"""

import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import warnings
warnings.filterwarnings('ignore')

# Page configuration
st.set_page_config(
    page_title="CLV Prediction Dashboard",
    page_icon="💰",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom CSS
st.markdown("""
<style>
    .main-header {
        font-size: 2.5rem;
        font-weight: bold;
        text-align: center;
        background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
        padding: 1rem;
    }
    .metric-card {
        background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
        padding: 1rem;
        border-radius: 1rem;
        color: white;
        text-align: center;
    }
    .insight-box {
        background-color: #f0f2f6;
        padding: 1rem;
        border-radius: 0.5rem;
        border-left: 4px solid #667eea;
        margin: 1rem 0;
    }
</style>
""", unsafe_allow_html=True)

# Load data function
@st.cache_data
def load_data():
    df = pd.read_csv('ecommerce_customer_churn_dataset.csv')
    return df

# Load cleaned data
@st.cache_data
def load_cleaned_data():
    # Apply cleaning steps
    df = load_data()
    
    # Convert columns to numeric where possible
    for col in df.columns:
        if df[col].dtype == 'object':
            try:
                df[col] = pd.to_numeric(df[col])
            except:
                pass
    
    # Handle missing values
    for col in df.columns:
        if df[col].dtype in ['float64', 'int64']:
            df[col].fillna(df[col].median(), inplace=True)
        else:
            df[col].fillna(df[col].mode()[0] if len(df[col].mode()) > 0 else 'Unknown', inplace=True)
    
    # Create CLV segments
    df['CLV_Segment'] = pd.qcut(df['Lifetime_Value'], q=4, labels=['Low', 'Medium', 'High', 'Very High'])
    
    return df

def main():
    # Header
    st.markdown('<div class="main-header">💰 Customer Lifetime Value Prediction Dashboard</div>', unsafe_allow_html=True)
    
    # Load data
    df = load_cleaned_data()
    
    # Sidebar
    with st.sidebar:
        st.image("https://img.icons8.com/color/96/000000/report-card.png", width=80)
        st.markdown("### Navigation")
        
        analysis_type = st.radio(
            "Select Analysis Type",
            ["📈 Overview", "CLV Analysis", "⚠️ Churn Analysis", "🌍 Geographic Analysis", "🎨 Custom Analysis"]
        )
        
        st.markdown("---")
        st.markdown("### Filters")
        
        # Filters
        countries = ['All'] + sorted(df['Country'].unique().tolist())
        selected_country = st.selectbox("Country", countries)
        
        clv_segments = ['All'] + sorted(df['CLV_Segment'].unique().tolist())
        selected_segment = st.selectbox("CLV Segment", clv_segments)
        
        st.markdown("---")
        st.markdown("###  Key Metrics")
        
        total_clv = df['Lifetime_Value'].sum()
        avg_clv = df['Lifetime_Value'].mean()
        churn_rate = (df['Churned'].sum() / len(df)) * 100
        
        st.metric("Total CLV", f"${total_clv:,.0f}")
        st.metric("Average CLV", f"${avg_clv:,.0f}")
        st.metric("Churn Rate", f"{churn_rate:.1f}%", delta="warning" if churn_rate > 30 else "good")
    
    # Filter data
    filtered_df = df.copy()
    if selected_country != 'All':
        filtered_df = filtered_df[filtered_df['Country'] == selected_country]
    if selected_segment != 'All':
        filtered_df = filtered_df[filtered_df['CLV_Segment'] == selected_segment]
    
    # Main content based on selection
    if analysis_type == "📈 Overview":
        st.markdown("##  Dashboard Overview")
        
        # Key metrics row
        col1, col2, col3, col4 = st.columns(4)
        
        with col1:
            st.markdown(f"""
            <div class="metric-card">
                <h3>Total Customers</h3>
                <h2>{len(filtered_df):,}</h2>
            </div>
            """, unsafe_allow_html=True)
        
        with col2:
            st.markdown(f"""
            <div class="metric-card">
                <h3>Total Revenue</h3>
                <h2>${filtered_df['Lifetime_Value'].sum():,.0f}</h2>
            </div>
            """, unsafe_allow_html=True)
        
        with col3:
            st.markdown(f"""
            <div class="metric-card">
                <h3>Avg CLV</h3>
                <h2>${filtered_df['Lifetime_Value'].mean():,.0f}</h2>
            </div>
            """, unsafe_allow_html=True)
        
        with col4:
            churn_rate_filtered = (filtered_df['Churned'].sum() / len(filtered_df)) * 100
            st.markdown(f"""
            <div class="metric-card">
                <h3>Churn Rate</h3>
                <h2>{churn_rate_filtered:.1f}%</h2>
            </div>
            """, unsafe_allow_html=True)
        
        # Charts
        col1, col2 = st.columns(2)
        
        with col1:
            st.markdown("### CLV Distribution by Churn Status")
            fig = px.box(filtered_df, x='Churned', y='Lifetime_Value', 
                        title="CLV Distribution",
                        labels={'Churned': 'Churn Status', 'Lifetime_Value': 'CLV ($)'},
                        color='Churned', color_discrete_map={0: '#2ecc71', 1: '#e74c3c'})
            fig.update_layout(showlegend=False)
            st.plotly_chart(fig, use_container_width=True)
        
        with col2:
            st.markdown("### Top 10 Countries by CLV")
            country_clv = filtered_df.groupby('Country')['Lifetime_Value'].mean().sort_values(ascending=False).head(10)
            fig = px.bar(x=country_clv.values, y=country_clv.index, orientation='h',
                        title="Average CLV by Country",
                        labels={'x': 'Average CLV ($)', 'y': 'Country'},
                        color=country_clv.values, color_continuous_scale='viridis')
            fig.update_layout(coloraxis_showscale=False)
            st.plotly_chart(fig, use_container_width=True)
        
        # CLV distribution histogram
        st.markdown("### CLV Distribution")
        fig = px.histogram(filtered_df, x='Lifetime_Value', nbins=50,
                          title="Customer Lifetime Value Distribution",
                          labels={'Lifetime_Value': 'CLV ($)'},
                          color_discrete_sequence=['#667eea'])
        fig.update_layout(bargap=0.1)
        st.plotly_chart(fig, use_container_width=True)
        
    elif analysis_type == "🎯 CLV Analysis":
        st.markdown("##  Customer Lifetime Value Analysis")
        
        # CLV by segment
        st.markdown("### CLV Segments Distribution")
        col1, col2 = st.columns(2)
        
        with col1:
            segment_counts = filtered_df['CLV_Segment'].value_counts()
            fig = px.pie(values=segment_counts.values, names=segment_counts.index,
                        title="Customer Distribution by CLV Segment",
                        color_discrete_sequence=px.colors.sequential.Viridis)
            st.plotly_chart(fig, use_container_width=True)
        
        with col2:
            segment_clv = filtered_df.groupby('CLV_Segment')['Lifetime_Value'].mean()
            fig = px.bar(x=segment_clv.index, y=segment_clv.values,
                        title="Average CLV by Segment",
                        labels={'x': 'CLV Segment', 'y': 'Average CLV ($)'},
                        color=segment_clv.index, color_discrete_sequence=px.colors.sequential.Viridis)
            fig.update_layout(showlegend=False)
            st.plotly_chart(fig, use_container_width=True)
        
        # CLV vs key metrics
        st.markdown("### CLV Correlation Analysis")
        
        corr_features = ['Total_Purchases', 'Average_Order_Value', 'Membership_Years', 
                         'Login_Frequency', 'Days_Since_Last_Purchase']
        
        fig = make_subplots(rows=2, cols=3, subplot_titles=[f'CLV vs {f}' for f in corr_features])
        
        for i, feature in enumerate(corr_features):
            row = i // 3 + 1
            col = i % 3 + 1
            fig.add_trace(
                go.Scatter(x=filtered_df[feature], y=filtered_df['Lifetime_Value'],
                          mode='markers', marker=dict(color='#667eea', size=5, opacity=0.6),
                          name=feature),
                row=row, col=col
            )
            fig.update_xaxes(title_text=feature, row=row, col=col)
            fig.update_yaxes(title_text="CLV ($)", row=row, col=col)
        
        fig.update_layout(height=600, title_text="CLV Relationships with Key Metrics",
                         showlegend=False)
        st.plotly_chart(fig, use_container_width=True)
        
        # Top customers
        st.markdown("### Top 20 Customers by CLV")
        top_customers = filtered_df.nlargest(20, 'Lifetime_Value')[['Lifetime_Value', 'Churned', 'Country', 'City', 'Membership_Years']]
        
        fig = px.bar(top_customers, x=range(len(top_customers)), y='Lifetime_Value',
                    title="Top Customers by Lifetime Value",
                    labels={'x': 'Customer Index', 'Lifetime_Value': 'CLV ($)'},
                    color='Churned', color_discrete_map={0: '#2ecc71', 1: '#e74c3c'})
        st.plotly_chart(fig, use_container_width=True)
        
    elif analysis_type == "⚠️ Churn Analysis":
        st.markdown("## ⚠️ Churn Risk Analysis")
        
        # Churn by segment
        col1, col2 = st.columns(2)
        
        with col1:
            churn_by_segment = filtered_df.groupby('CLV_Segment')['Churned'].mean() * 100
            fig = px.bar(x=churn_by_segment.index, y=churn_by_segment.values,
                        title="Churn Rate by CLV Segment",
                        labels={'x': 'CLV Segment', 'y': 'Churn Rate (%)'},
                        color=churn_by_segment.values, color_continuous_scale='RdYlGn_r')
            fig.update_layout(coloraxis_showscale=False)
            st.plotly_chart(fig, use_container_width=True)
        
        with col2:
            churn_by_country = filtered_df.groupby('Country')['Churned'].mean().sort_values(ascending=False).head(10) * 100
            fig = px.bar(x=churn_by_country.values, y=churn_by_country.index, orientation='h',
                        title="Churn Rate by Country",
                        labels={'x': 'Churn Rate (%)', 'y': 'Country'},
                        color=churn_by_country.values, color_continuous_scale='RdYlGn_r')
            fig.update_layout(coloraxis_showscale=False)
            st.plotly_chart(fig, use_container_width=True)
        
        # Churn predictors
        st.markdown("### Key Churn Predictors")
        
        predictor_features = ['Days_Since_Last_Purchase', 'Customer_Service_Calls', 
                             'Cart_Abandonment_Rate', 'Login_Frequency', 'Email_Open_Rate']
        
        fig = make_subplots(rows=3, cols=2, subplot_titles=[f'Churn vs {f}' for f in predictor_features])
        
        for i, feature in enumerate(predictor_features):
            row = i // 2 + 1
            col = i % 2 + 1
            churned_data = filtered_df[filtered_df['Churned'] == 1][feature]
            not_churned_data = filtered_df[filtered_df['Churned'] == 0][feature]
            
            fig.add_trace(go.Box(y=churned_data, name='Churned', marker_color='#e74c3c'), row=row, col=col)
            fig.add_trace(go.Box(y=not_churned_data, name='Not Churned', marker_color='#2ecc71'), row=row, col=col)
            fig.update_yaxes(title_text=feature, row=row, col=col)
        
        fig.update_layout(height=800, title_text="Churn Risk Factors Analysis", showlegend=False)
        st.plotly_chart(fig, use_container_width=True)
        
    elif analysis_type == "🌍 Geographic Analysis":
        st.markdown("## Geographic Analysis")
        
        # World map
        country_stats = filtered_df.groupby('Country').agg({
            'Lifetime_Value': ['mean', 'sum'],
            'Churned': 'mean'
            
        }).round(2)
        
        country_stats.columns = ['Avg_CLV', 'Total_CLV', 'Churn_Rate']
        country_stats['Churn_Rate'] = country_stats['Churn_Rate'] * 100
        country_stats = country_stats.reset_index()
        
        fig = px.choropleth(country_stats, locations='Country', locationmode='country names',
                           color='Avg_CLV', hover_name='Country',
                           title="Average CLV by Country",
                           color_continuous_scale='Viridis')
        fig.update_layout(height=500)
        st.plotly_chart(fig, use_container_width=True)
        
        # Country comparison table
        st.markdown("### Country Performance Metrics")
        st.dataframe(country_stats.sort_values('Total_CLV', ascending=False), use_container_width=True)
        
        # City-level analysis (top cities)
        st.markdown("### Top Cities by CLV")
        city_stats = filtered_df.groupby('City').agg({
            'Lifetime_Value': 'mean',
            'Churned': 'mean'
        }).round(2)
        city_stats.columns = ['Avg_CLV', 'Churn_Rate']
        city_stats['Churn_Rate'] = city_stats['Churn_Rate'] * 100
        city_stats = city_stats.sort_values('Avg_CLV', ascending=False).head(15)
        city_stats = city_stats.reset_index()
        
        fig = px.bar(city_stats, x='City', y='Avg_CLV', title="Top 15 Cities by Average CLV",
                    labels={'City': 'City', 'Avg_CLV': 'Average CLV ($)'},
                    color='Churn_Rate', color_continuous_scale='RdYlGn_r')
        st.plotly_chart(fig, use_container_width=True)
        
    elif analysis_type == "🎨 Custom Analysis":
        st.markdown("## Custom Analysis")
        
        # Feature selection
        st.markdown("### Select Features for Analysis")
        
        numeric_cols = filtered_df.select_dtypes(include=['float64', 'int64']).columns.tolist()
        exclude_cols = ['Customer ID', 'Lifetime_Value', 'Churned']
        feature_cols = [c for c in numeric_cols if c not in exclude_cols][:10]
        
        selected_x = st.selectbox("X-Axis Feature", feature_cols)
        selected_y = st.selectbox("Y-Axis Feature", ['Lifetime_Value', 'Churned'])
        
        # Color by
        color_by = st.selectbox("Color By", ['Churned', 'CLV_Segment', 'Country'])
        
        if selected_y == 'Lifetime_Value':
            fig = px.scatter(filtered_df, x=selected_x, y=selected_y, color=color_by,
                            title=f"{selected_x} vs {selected_y}",
                            labels={selected_x: selected_x, selected_y: 'CLV ($)'},
                            hover_data=['Country', 'City', 'CLV_Segment'])
        else:
            fig = px.box(filtered_df, x=selected_x, y=selected_y, color=color_by,
                        title=f"{selected_x} vs Churn Status",
                        labels={selected_x: selected_x, selected_y: 'Churn Status'})
        
        st.plotly_chart(fig, use_container_width=True)
        
        # Correlation heatmap
        st.markdown("### Correlation Heatmap")
        selected_features = st.multiselect("Select features for correlation", feature_cols, default=feature_cols[:8])
        
        if selected_features:
            corr_data = filtered_df[selected_features + ['Lifetime_Value']].corr()
            fig = px.imshow(corr_data, text_auto=True, aspect="auto",
                           title="Feature Correlation Matrix",
                           color_continuous_scale='RdBu_r')
            fig.update_layout(height=600)
            st.plotly_chart(fig, use_container_width=True)
    
    # Insights section
    st.markdown("---")
    st.markdown("###  Key Insights")
    
    col1, col2, col3 = st.columns(3)
    
    with col1:
        st.markdown("""
        <div class="insight-box">
            <h4>💰 Top CLV Drivers</h4>
            <ul>
                <li>Total Purchases</li>
                <li>Average Order Value</li>
                <li>Membership Years</li>
                <li>Login Frequency</li>
            </ul>
        </div>
        """, unsafe_allow_html=True)
    
    with col2:
        st.markdown("""
        <div class="insight-box">
            <h4>⚠️ Churn Risk Factors</h4>
            <ul>
                <li>High Days Since Last Purchase</li>
                <li>High Cart Abandonment Rate</li>
                <li>Low Login Frequency</li>
                <li>High Customer Service Calls</li>
            </ul>
        </div>
        """, unsafe_allow_html=True)
    
    with col3:
        st.markdown("""
        <div class="insight-box">
            <h4>🌍 Geographic Insights</h4>
            <ul>
                <li>USA has highest customer concentration</li>
                <li>Australia shows high average CLV</li>
                <li>India shows growth opportunity</li>
            </ul>
        </div>
        """, unsafe_allow_html=True)

if __name__ == "__main__":
    main()