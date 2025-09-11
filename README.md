# Groundwater Level Prediction Dashboard

A comprehensive Streamlit application for analyzing groundwater data and predicting water levels using machine learning.

## Features

- 📊 **Data Visualization**: Interactive time series plots, correlation analysis, and environmental factor monitoring
- 🤖 **Machine Learning**: Train models using Random Forest, Gradient Boosting, or Linear Regression
- 🔮 **Predictions**: Make real-time predictions based on environmental conditions
- 📈 **Model Evaluation**: Comprehensive performance metrics and feature importance analysis
- 💾 **Model Management**: Export and import trained models
- 📱 **Responsive Design**: Modern, user-friendly interface

## Installation

1. Install the required dependencies:
```bash
pip install -r requirements.txt
```

2. Run the Streamlit application:
```bash
streamlit run streamlit_ml_groundwater_app.py
```

## Usage

1. **Data Loading**: Upload your CSV file or use the default dataset
2. **Data Exploration**: Use the visualization tabs to explore your data
3. **Model Training**: Select features and train a machine learning model
4. **Predictions**: Use the prediction interface to forecast water levels
5. **Model Management**: Export trained models for future use

## Data Format

Your CSV file should contain the following columns:
- `Date`: Date in YYYY-MM-DD format
- `Water_Level_m`: Water level in meters (target variable)
- `Temperature_C`: Temperature in Celsius
- `Rainfall_mm`: Rainfall in millimeters
- `pH`: pH value
- `Dissolved_Oxygen_mg_L`: Dissolved oxygen in mg/L

## Model Features

The application automatically creates additional features for better prediction:
- **Temporal Features**: Year, Month, Day, Day of Year
- **Lag Features**: Previous water levels and rainfall
- **Rolling Averages**: 7-day moving averages

## Groundwater Status Classification

- **Safe ✅**: Water level > 5m
- **Semi-Critical ⚠️**: Water level 3-5m
- **Critical ❗**: Water level 2-3m
- **Over-exploited ❌**: Water level < 2m

## Technical Details

- **Frameworks**: Streamlit, Scikit-learn, Plotly, Pandas
- **Models**: Random Forest, Gradient Boosting, Linear Regression
- **Evaluation**: R², RMSE, MAE, Cross-validation
- **Features**: Automatic feature engineering and selection

## Support

For questions or issues, please contact the development team.
