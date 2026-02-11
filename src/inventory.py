import pandas as pd
import numpy as np
import joblib
from scipy.stats import norm

from src.feature_engineering import prepare_features
from src.forecasting import time_series_split


# -------------------------------
# Load trained model
# -------------------------------
def load_model():
    return joblib.load("models/xgboost_model_improved.pkl")


# -------------------------------
# Prepare data
# -------------------------------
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


# -------------------------------
# Generate forecast
# -------------------------------
def generate_forecast(model, df):

    train, test = time_series_split(df)

    X_test = test.drop(columns=["Sales", "Date"])
    log_preds = model.predict(X_test)
    preds = np.expm1(log_preds)

    test["Forecast"] = preds
    test["Error"] = test["Sales"] - test["Forecast"]

    return test


# -------------------------------
# Inventory & Cost Optimization
# -------------------------------
def optimize_inventory(
    test_df,
    service_level=0.95,
    lead_time_days=7,
    unit_cost=20,
    holding_cost_rate=0.20,
    ordering_cost=500
):

    # Annual demand approximation
    avg_daily_demand = test_df.groupby("Store")["Forecast"].mean()
    annual_demand = avg_daily_demand * 365

    # Forecast error volatility
    demand_std = test_df.groupby("Store")["Error"].std().fillna(0)

    Z = norm.ppf(service_level)

    inventory = pd.DataFrame({
        "AvgDailyDemand": avg_daily_demand,
        "AnnualDemand": annual_demand,
        "DemandStdDev": demand_std
    })

    # Safety Stock
    inventory["SafetyStock"] = (
        Z * inventory["DemandStdDev"] * np.sqrt(lead_time_days)
    )

    # Reorder Point
    inventory["ReorderPoint"] = (
        inventory["AvgDailyDemand"] * lead_time_days
        + inventory["SafetyStock"]
    )

    # Holding cost per unit per year
    holding_cost_per_unit = unit_cost * holding_cost_rate

    # EOQ Calculation
    inventory["EOQ"] = np.sqrt(
        (2 * inventory["AnnualDemand"] * ordering_cost)
        / holding_cost_per_unit
    )

    # Annual Ordering Cost
    inventory["AnnualOrderingCost"] = (
        (inventory["AnnualDemand"] / inventory["EOQ"])
        * ordering_cost
    )

    # Annual Holding Cost
    inventory["AnnualHoldingCost"] = (
        (inventory["EOQ"] / 2) * holding_cost_per_unit
    )

    # Safety Stock Holding Cost
    inventory["SafetyStockHoldingCost"] = (
        inventory["SafetyStock"] * holding_cost_per_unit
    )

    # Total Annual Inventory Cost
    inventory["TotalAnnualInventoryCost"] = (
        inventory["AnnualOrderingCost"]
        + inventory["AnnualHoldingCost"]
        + inventory["SafetyStockHoldingCost"]
    )

    # Working Capital (Inventory Value)
    inventory["WorkingCapitalTiedUp"] = (
        (inventory["EOQ"] / 2 + inventory["SafetyStock"])
        * unit_cost
    )

    return inventory.sort_values(
        "TotalAnnualInventoryCost", ascending=False
    )


# -------------------------------
# Main Execution
# -------------------------------
if __name__ == "__main__":

    print("Loading model...")
    model = load_model()

    print("Preparing data...")
    df = prepare_data()

    print("Generating forecast...")
    forecast_df = generate_forecast(model, df)

    print("Running Inventory Capital Optimization...")

    inventory_results = optimize_inventory(
        forecast_df,
        service_level=0.95,
        lead_time_days=7,
        unit_cost=20,
        holding_cost_rate=0.20,
        ordering_cost=500
    )

    print("\nTop 10 Stores by Total Inventory Cost:")
    print(inventory_results.head(10))

    print("\nTop 10 Stores by Working Capital Requirement:")
    print(
        inventory_results.sort_values(
            "WorkingCapitalTiedUp",
            ascending=False
        ).head(10)
    )
