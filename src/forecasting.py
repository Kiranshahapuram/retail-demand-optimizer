import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from xgboost import XGBRegressor
from sklearn.metrics import mean_squared_error, mean_absolute_percentage_error
import joblib

from src.feature_engineering import prepare_features


# -------------------------------
# Time Series Split
# -------------------------------
def time_series_split(df):
    df = df.sort_values("Date")
    split_date = df["Date"].max() - pd.Timedelta(weeks=6)

    train = df[df["Date"] <= split_date]
    test = df[df["Date"] > split_date]

    return train, test


# -------------------------------
# Train Model
# -------------------------------
def train_model(X_train, y_train_log):
    model = XGBRegressor(
        n_estimators=600,
        learning_rate=0.03,
        max_depth=8,
        subsample=0.8,
        colsample_bytree=0.8,
        random_state=42,
        n_jobs=-1
    )

    model.fit(X_train, y_train_log)
    return model


# -------------------------------
# Evaluate Model
# -------------------------------
def evaluate_model(model, X_test, y_test, test_df):

    log_preds = model.predict(X_test)
    preds = np.expm1(log_preds)

    rmse = np.sqrt(mean_squared_error(y_test, preds))
    mape = mean_absolute_percentage_error(y_test, preds)

    print("\nModel Performance (Improved Log Model):")
    print(f"RMSE: {rmse:.2f}")
    print(f"MAPE: {mape:.4f}")

    results = test_df.copy()
    results["Predictions"] = preds

    # Updated groupby to avoid deprecation warning
    store_mape = (
        results.groupby("Store", as_index=True)[["Sales", "Predictions"]]
        .apply(lambda x: mean_absolute_percentage_error(x["Sales"], x["Predictions"]))
        .sort_values(ascending=False)
    )

    print("\nTop 10 Worst Performing Stores (MAPE):")
    print(store_mape.head(10))

    print("\nTop 10 Best Performing Stores (MAPE):")
    print(store_mape.tail(10))

    # Plot worst store
    worst_store = store_mape.index[0]
    print(f"\nAnalyzing worst store: {worst_store}")

    worst_data = results[results["Store"] == worst_store]

    plt.figure(figsize=(12,6))
    plt.plot(worst_data["Date"], worst_data["Sales"], label="Actual")
    plt.plot(worst_data["Date"], worst_data["Predictions"], label="Predicted")
    plt.legend()
    plt.title(f"Store {worst_store} - Actual vs Predicted")
    plt.xticks(rotation=45)
    plt.tight_layout()
    plt.show()

    return preds


# -------------------------------
# Main Execution
# -------------------------------
if __name__ == "__main__":

    print("Running feature engineering pipeline...")
    df = prepare_features()

    # Fix dtype warning permanently by ensuring low_memory=False in feature_engineering.py load_data()

    # Remove unused / leakage columns
    df = df.drop(columns=["CompetitionOpenSince"], errors="ignore")
    df = df.drop(columns=["Customers"], errors="ignore")

    # -------------------------------
    # NEW FEATURES (Spike Handling)
    # -------------------------------

    # Explicit holiday flag
    df["IsHoliday"] = df["StateHoliday"].apply(lambda x: 0 if x == "0" else 1)

    # Promo-Holiday interaction
    df["PromoHolidayInteraction"] = df["Promo"] * df["IsHoliday"]

    print("Encoding categorical variables...")

    categorical_cols = [
        "StateHoliday",
        "StoreType",
        "Assortment",
        "PromoInterval"
    ]

    df = pd.get_dummies(df, columns=categorical_cols, drop_first=True)

    print("Splitting data...")
    train, test = time_series_split(df)

    X_train = train.drop(columns=["Sales", "Date"])
    y_train = train["Sales"]

    X_test = test.drop(columns=["Sales", "Date"])
    y_test = test["Sales"]

    # Log-transform target
    y_train_log = np.log1p(y_train)

    print("Training Improved XGBoost model...")
    model = train_model(X_train, y_train_log)

    print("Evaluating model...")
    preds = evaluate_model(model, X_test, y_test, test)

    joblib.dump(model, "models/xgboost_model_improved.pkl")
    print("\nModel saved to models/xgboost_model_improved.pkl")

    # -------------------------------
    # Feature Importance
    # -------------------------------

    print("\nTop 10 Important Features:")

    importance = model.feature_importances_
    features = X_train.columns
    feat_imp = pd.Series(importance, index=features).sort_values(ascending=False)

    print(feat_imp.head(10))

    plt.figure(figsize=(10,6))
    feat_imp.head(15).plot(kind="barh")
    plt.gca().invert_yaxis()
    plt.title("Top 15 Feature Importances")
    plt.tight_layout()
    plt.show()
