import sys
import os

# Fix module path
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

import streamlit as st
import pandas as pd
import numpy as np
import joblib
import matplotlib.pyplot as plt
from scipy.stats import norm

from src.feature_engineering import prepare_features
from src.forecasting import time_series_split

st.set_page_config(page_title="Retail Inventory Capital Optimization", layout="wide")

st.title("📦 Retail Demand Forecasting & Capital Optimization Dashboard")


# ----------------------------
# Load Model
# ----------------------------
@st.cache_resource
def load_model():
    return joblib.load("models/xgboost_model_improved.pkl")

model = load_model()


# ----------------------------
# Prepare Data
# ----------------------------
@st.cache_data
def prepare_data():
    df = prepare_features()

    df = df.drop(columns=["CompetitionOpenSince"], errors="ignore")
    df = df.drop(columns=["Customers"], errors="ignore")

    df["IsHoliday"] = df["StateHoliday"].apply(lambda x: 0 if x == "0" else 1)
    df["PromoHolidayInteraction"] = df["Promo"] * df["IsHoliday"]

    categorical_cols = [
        "StateHoliday",
        "StoreType",
        "Assortment",
        "PromoInterval"
    ]

    df = pd.get_dummies(df, columns=categorical_cols, drop_first=True)

    return df


df = prepare_data()
train, test = time_series_split(df)

# Forecast
X_test = test.drop(columns=["Sales", "Date"])
log_preds = model.predict(X_test)
preds = np.expm1(log_preds)

test["Forecast"] = preds
test["Error"] = test["Sales"] - test["Forecast"]


# ----------------------------
# Sidebar Controls
# ----------------------------
st.sidebar.header("⚙ Inventory Parameters")

store_list = sorted(test["Store"].unique())
selected_store = st.sidebar.selectbox("Select Store", store_list)

service_level = st.sidebar.slider(
    "Service Level",
    min_value=0.80,
    max_value=0.99,
    value=0.95,
    step=0.01
)

lead_time = st.sidebar.slider(
    "Lead Time (Days)",
    min_value=1,
    max_value=30,
    value=7
)

unit_cost = st.sidebar.number_input("Unit Cost ($)", value=20.0)
holding_cost_rate = st.sidebar.slider("Holding Cost Rate (%)", 5, 40, 20) / 100
ordering_cost = st.sidebar.number_input("Ordering Cost per Order ($)", value=500.0)


# ----------------------------
# STORE-LEVEL CALCULATIONS
# ----------------------------
store_data = test[test["Store"] == selected_store]

avg_daily_demand = store_data["Forecast"].mean()
annual_demand = avg_daily_demand * 365
demand_std = store_data["Error"].std()

Z = norm.ppf(service_level)

safety_stock = Z * demand_std * np.sqrt(lead_time)
reorder_point = avg_daily_demand * lead_time + safety_stock

holding_cost_per_unit = unit_cost * holding_cost_rate

eoq = np.sqrt((2 * annual_demand * ordering_cost) / holding_cost_per_unit)

annual_ordering_cost = (annual_demand / eoq) * ordering_cost
annual_holding_cost = (eoq / 2) * holding_cost_per_unit
safety_stock_holding_cost = safety_stock * holding_cost_per_unit

total_inventory_cost = (
    annual_ordering_cost
    + annual_holding_cost
    + safety_stock_holding_cost
)

working_capital = (eoq / 2 + safety_stock) * unit_cost


# ----------------------------
# EXECUTIVE SUMMARY PANEL
# ----------------------------
st.markdown("## 📊 Executive Summary")

col1, col2, col3, col4 = st.columns(4)

col1.metric("Avg Daily Demand", f"{avg_daily_demand:,.0f}")
col2.metric("EOQ", f"{eoq:,.0f}")
col3.metric("Total Annual Inventory Cost ($)", f"{total_inventory_cost:,.0f}")
col4.metric("Working Capital Tied Up ($)", f"{working_capital:,.0f}")

if demand_std > 2000:
    st.error("⚠ High Volatility Store — Elevated Capital Risk")
elif demand_std > 1000:
    st.warning("Moderate Volatility Store")
else:
    st.success("Stable Store — Lower Inventory Risk")

st.markdown("---")


# ----------------------------
# FORECAST VISUAL
# ----------------------------
st.subheader("📈 Actual vs Forecast")

fig, ax = plt.subplots(figsize=(12,5))
ax.plot(store_data["Date"], store_data["Sales"], label="Actual")
ax.plot(store_data["Date"], store_data["Forecast"], label="Forecast")
ax.legend()
plt.xticks(rotation=45)
st.pyplot(fig)


# ----------------------------
# COST BREAKDOWN
# ----------------------------
st.subheader("💰 Annual Cost Breakdown")

cost_df = pd.DataFrame({
    "Cost Type": [
        "Ordering Cost",
        "Cycle Holding Cost",
        "Safety Stock Holding Cost"
    ],
    "Amount": [
        annual_ordering_cost,
        annual_holding_cost,
        safety_stock_holding_cost
    ]
})

st.bar_chart(cost_df.set_index("Cost Type"))


# ----------------------------
# SERVICE LEVEL SENSITIVITY
# ----------------------------
st.subheader("📉 Service Level vs Total Inventory Cost")

service_levels = np.linspace(0.80, 0.99, 20)
total_costs = []

for sl in service_levels:
    Z_temp = norm.ppf(sl)
    ss_temp = Z_temp * demand_std * np.sqrt(lead_time)
    ss_holding_temp = ss_temp * holding_cost_per_unit

    total_temp = (
        annual_ordering_cost
        + annual_holding_cost
        + ss_holding_temp
    )

    total_costs.append(total_temp)

fig2, ax2 = plt.subplots()
ax2.plot(service_levels, total_costs)
ax2.set_xlabel("Service Level")
ax2.set_ylabel("Total Annual Inventory Cost ($)")
st.pyplot(fig2)


# ----------------------------
# TOP-RISK STORES PANEL
# ----------------------------
st.markdown("## 🚨 Top Risk Stores Ranking")

risk_df = test.groupby("Store").agg(
    AvgDemand=("Forecast", "mean"),
    DemandStdDev=("Error", "std")
)

risk_df["VolatilityScore"] = risk_df["DemandStdDev"]
risk_df = risk_df.sort_values("VolatilityScore", ascending=False)

st.dataframe(risk_df.head(10))

st.caption("Stores ranked by forecast volatility (higher = higher safety stock requirement).")
