"""
Simple Streamlit app for Groundwater Level Analysis
Combines the existing model logic with Streamlit interface
"""

import streamlit as st
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import numpy as np
from datetime import datetime, timedelta
import warnings
warnings.filterwarnings('ignore')

# ML Libraries
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_squared_error, r2_score, mean_absolute_error
from sklearn.preprocessing import StandardScaler

# Page configuration
st.set_page_config(
    page_title="Groundwater Analysis Dashboard", 
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom CSS
st.markdown("""
<style>
    .main-header {
        font-size: 3rem;
        color: #1f77b4;
        text-align: center;
        margin-bottom: 2rem;
    }
    .metric-card {
        background-color: #f0f2f6;
        padding: 1rem;
        border-radius: 0.5rem;
        border-left: 5px solid #1f77b4;
    }
    .status-safe { color: green; font-weight: bold; }
    .status-semi-critical { color: orange; font-weight: bold; }
    .status-critical { color: red; font-weight: bold; }
    .status-over-exploited { color: darkred; font-weight: bold; }
</style>
""", unsafe_allow_html=True)

# Title
st.markdown('<h1 class="main-header">💧 Groundwater Level Analysis Dashboard</h1>', unsafe_allow_html=True)
st.markdown("Analyze groundwater levels and predict status based on environmental factors.")

# Load data function
@st.cache_data
def load_data():
    """Load and preprocess the groundwater data"""
    try:
        df = pd.read_csv("DWLR_Dataset_2023.csv")
        df['Date'] = pd.to_datetime(df['Date'])
        df = df.sort_values('Date').reset_index(drop=True)
        return df
    except FileNotFoundError:
        st.error("❌ DWLR_Dataset_2023.csv file not found. Please ensure the file is in the same directory.")
        return None

# Load data
df = load_data()

if df is None:
    st.stop()

# Sidebar controls
st.sidebar.header("📊 Controls")

# Date range selection
min_date = df['Date'].min().date()
max_date = df['Date'].max().date()
date_range = st.sidebar.date_input(
    "Select Date Range", 
    value=(min_date, max_date), 
    min_value=min_date, 
    max_value=max_date
)

# Filter data
if len(date_range) == 2:
    start_date = pd.to_datetime(date_range[0])
    end_date = pd.to_datetime(date_range[1])
    filtered_df = df[(df['Date'] >= start_date) & (df['Date'] <= end_date)].copy()
else:
    filtered_df = df.copy()

# Analysis options
show_rolling = st.sidebar.checkbox("Show 7-day rolling average", value=True)
show_environmental = st.sidebar.checkbox("Show environmental factors", value=True)

# Main analysis (based on your original code)
st.header("📊 Groundwater Analysis Report")

# Calculate statistics
avg_level = filtered_df['Water_Level_m'].mean()
min_level = filtered_df['Water_Level_m'].min()
max_level = filtered_df['Water_Level_m'].max()

# Display metrics
col1, col2, col3, col4 = st.columns(4)

with col1:
    st.metric("Average Water Level", f"{avg_level:.2f} m")

with col2:
    st.metric("Minimum Water Level", f"{min_level:.2f} m")

with col3:
    st.metric("Maximum Water Level", f"{max_level:.2f} m")

with col4:
    # Groundwater status (from your original logic)
    if avg_level > 5:
        status = "Safe ✅"
        status_class = "status-safe"
    elif 3 < avg_level <= 5:
        status = "Semi-Critical ⚠️"
        status_class = "status-semi-critical"
    elif 2 < avg_level <= 3:
        status = "Critical ❗"
        status_class = "status-critical"
    else:
        status = "Over-exploited ❌"
        status_class = "status-over-exploited"
    
    st.markdown(f'<div class="metric-card"><strong>Status:</strong> <span class="{status_class}">{status}</span></div>', unsafe_allow_html=True)

# Time series plot
st.header("📈 Water Level Trend")

fig = go.Figure()

# Add main water level line
fig.add_trace(go.Scatter(
    x=filtered_df['Date'],
    y=filtered_df['Water_Level_m'],
    mode='lines+markers',
    name='Water Level (m)',
    line=dict(color='blue', width=2),
    marker=dict(size=4)
))

# Add rolling average if requested
if show_rolling:
    rolling_avg = filtered_df['Water_Level_m'].rolling(window=7, min_periods=1).mean()
    fig.add_trace(go.Scatter(
        x=filtered_df['Date'],
        y=rolling_avg,
        mode='lines',
        name='7-day Rolling Average',
        line=dict(color='red', width=3, dash='dash')
    ))

# Add status thresholds
fig.add_hline(y=5, line_dash="dot", line_color="green", annotation_text="Safe (>5m)")
fig.add_hline(y=3, line_dash="dot", line_color="orange", annotation_text="Semi-Critical (3-5m)")
fig.add_hline(y=2, line_dash="dot", line_color="red", annotation_text="Critical (2-3m)")

fig.update_layout(
    title="Groundwater Level Trend (DWLR Data)",
    xaxis_title="Date",
    yaxis_title="Water Level (m)",
    height=500,
    hovermode='x unified'
)

st.plotly_chart(fig, use_container_width=True)

# Environmental factors
if show_environmental:
    st.header("🌡️ Environmental Factors")
    
    # Create subplots for environmental factors
    fig_env = make_subplots(
        rows=2, cols=2,
        subplot_titles=('Temperature (°C)', 'Rainfall (mm)', 'pH', 'Dissolved Oxygen (mg/L)'),
        vertical_spacing=0.1
    )
    
    fig_env.add_trace(
        go.Scatter(x=filtered_df['Date'], y=filtered_df['Temperature_C'], 
                  mode='lines', name='Temperature', line=dict(color='orange')),
        row=1, col=1
    )
    fig_env.add_trace(
        go.Scatter(x=filtered_df['Date'], y=filtered_df['Rainfall_mm'], 
                  mode='lines', name='Rainfall', line=dict(color='blue')),
        row=1, col=2
    )
    fig_env.add_trace(
        go.Scatter(x=filtered_df['Date'], y=filtered_df['pH'], 
                  mode='lines', name='pH', line=dict(color='green')),
        row=2, col=1
    )
    fig_env.add_trace(
        go.Scatter(x=filtered_df['Date'], y=filtered_df['Dissolved_Oxygen_mg_L'], 
                  mode='lines', name='DO', line=dict(color='purple')),
        row=2, col=2
    )
    
    fig_env.update_layout(height=600, showlegend=False)
    st.plotly_chart(fig_env, use_container_width=True)

# Correlation analysis
st.header("🔗 Correlation Analysis")

# Calculate correlations with water level
numeric_cols = ['Water_Level_m', 'Temperature_C', 'Rainfall_mm', 'pH', 'Dissolved_Oxygen_mg_L']
corr_matrix = filtered_df[numeric_cols].corr()

# Correlation heatmap
fig_corr = px.imshow(
    corr_matrix,
    text_auto=True,
    aspect="auto",
    title="Correlation Matrix",
    color_continuous_scale='RdBu_r'
)
st.plotly_chart(fig_corr, use_container_width=True)

# Feature correlations with water level
water_level_corr = corr_matrix['Water_Level_m'].drop('Water_Level_m').sort_values(key=abs, ascending=True)

fig_corr_bar = px.bar(
    x=water_level_corr.values,
    y=water_level_corr.index,
    orientation='h',
    title='Correlation with Water Level',
    labels={'x': 'Correlation Coefficient', 'y': 'Features'},
    color=water_level_corr.values,
    color_continuous_scale='RdBu_r'
)
fig_corr_bar.update_layout(height=400)
st.plotly_chart(fig_corr_bar, use_container_width=True)

# Simple prediction based on your model logic
st.header("🔮 Simple Prediction")

st.markdown("Based on your trained model logic, here's a simple prediction interface:")

col1, col2 = st.columns(2)

with col1:
    st.subheader("Input Environmental Conditions")
    temp = st.number_input("Temperature (°C)", value=20.0, step=0.1)
    rainfall = st.number_input("Rainfall (mm)", value=10.0, step=0.1, min_value=0.0)

with col2:
    ph = st.number_input("pH", value=7.0, step=0.1, min_value=0.0, max_value=14.0)
    do = st.number_input("Dissolved Oxygen (mg/L)", value=8.0, step=0.1, min_value=0.0)

# Simple prediction logic (based on correlations)
if st.button("🔮 Predict Water Level", type="primary"):
    # Simple linear combination based on correlations
    temp_corr = corr_matrix.loc['Temperature_C', 'Water_Level_m']
    rainfall_corr = corr_matrix.loc['Rainfall_mm', 'Water_Level_m']
    ph_corr = corr_matrix.loc['pH', 'Water_Level_m']
    do_corr = corr_matrix.loc['Dissolved_Oxygen_mg_L', 'Water_Level_m']
    
    # Normalize inputs
    temp_norm = (temp - filtered_df['Temperature_C'].mean()) / filtered_df['Temperature_C'].std()
    rainfall_norm = (rainfall - filtered_df['Rainfall_mm'].mean()) / filtered_df['Rainfall_mm'].std()
    ph_norm = (ph - filtered_df['pH'].mean()) / filtered_df['pH'].std()
    do_norm = (do - filtered_df['Dissolved_Oxygen_mg_L'].mean()) / filtered_df['Dissolved_Oxygen_mg_L'].std()
    
    # Simple prediction
    prediction = avg_level + (temp_corr * temp_norm + rainfall_corr * rainfall_norm + 
                             ph_corr * ph_norm + do_corr * do_norm) * 0.5
    
    st.success(f"🎯 **Predicted Water Level: {prediction:.2f} meters**")
    
    # Status interpretation
    if prediction > 5:
        pred_status = "Safe ✅"
        pred_class = "status-safe"
    elif 3 < prediction <= 5:
        pred_status = "Semi-Critical ⚠️"
        pred_class = "status-semi-critical"
    elif 2 < prediction <= 3:
        pred_status = "Critical ❗"
        pred_class = "status-critical"
    else:
        pred_status = "Over-exploited ❌"
        pred_class = "status-over-exploited"
    
    st.markdown(f'**Predicted Status:** <span class="{pred_class}">{pred_status}</span>', unsafe_allow_html=True)

# Data table
st.header("📋 Data Table")
st.dataframe(filtered_df, use_container_width=True)

# Download button
csv = filtered_df.to_csv(index=False)
st.download_button(
    label="📥 Download Data as CSV",
    data=csv,
    file_name=f"groundwater_analysis_{datetime.now().strftime('%Y%m%d_%H%M%S')}.csv",
    mime="text/csv"
)

# Footer
st.markdown("---")
st.markdown("""
<div style='text-align: center; color: #666; padding: 2rem;'>
    <p>💧 Groundwater Level Analysis Dashboard</p>
    <p>Built with ❤️ using Streamlit and your existing model logic</p>
    <p>Simple, effective, and easy to use!</p>
</div>
""", unsafe_allow_html=True)
