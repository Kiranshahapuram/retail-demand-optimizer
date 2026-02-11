# Retail Demand Forecasting & Inventory Capital Optimization System

## Overview

This project builds an end-to-end retail demand forecasting and
inventory optimization system using the Rossmann Store Sales dataset.  
It combines machine learning-based demand forecasting with
service-level-driven inventory policy design and capital optimization.

The system translates forecast uncertainty into safety stock, reorder
point, EOQ, and total inventory cost decisions, exposed through an
interactive executive dashboard.

------------------------------------------------------------------------

## Key Features

-   Time-series demand forecasting using XGBoost (\~10% MAPE)
-   Leakage-free modeling with lag and rolling features
-   Store-level forecast volatility analysis
-   Service-level-based safety stock calculation
-   Economic Order Quantity (EOQ) optimization
-   Annual inventory cost and working capital estimation
-   Interactive Streamlit dashboard for scenario simulation

------------------------------------------------------------------------

## Project Structure

    retail-demand-optimizer/
    │
    ├── src/
    │   ├── feature_engineering.py
    │   ├── forecasting.py
    │   ├── inventory.py
    │
    ├── app/
    │   └── main.py
    │
    ├── models/
    │   └── xgboost_model_improved.pkl
    │
    ├── data/
    │   └── raw/
    │
    ├── README.md
    └── .gitignore

------------------------------------------------------------------------

## Installation

### 1. Clone Repository

    git clone <your-repo-link>
    cd retail-demand-optimizer

### 2. Create Virtual Environment

    python -m venv venv
    venv\Scripts\activate

### 3. Install Dependencies

    pip install pandas numpy xgboost scikit-learn matplotlib streamlit scipy joblib

------------------------------------------------------------------------

## Train Forecasting Model

    python -m src.forecasting

This will: - Run feature engineering - Train the XGBoost model - Save
the trained model in `models/`

------------------------------------------------------------------------

## Run Inventory Optimization

    python -m src.inventory

This computes: - Safety stock - Reorder point - EOQ - Annual ordering
and holding cost - Total annual inventory cost - Working capital
requirement

------------------------------------------------------------------------

## Launch Dashboard

    streamlit run app/main.py

The dashboard allows: - Store selection - Service level simulation -
Lead time adjustment - Cost parameter tuning - Capital impact
visualization - Risk-based store ranking

------------------------------------------------------------------------

## Business Impact

This system enables:

-   Demand-driven inventory planning
-   Capital-efficient stock policies
-   Volatility-based risk prioritization
-   Service-level tradeoff simulation
-   Store-level working capital optimization

------------------------------------------------------------------------

## Technologies Used

-   Python
-   XGBoost
-   Pandas
-   Scikit-learn
-   Streamlit
-   SciPy
-   Matplotlib
