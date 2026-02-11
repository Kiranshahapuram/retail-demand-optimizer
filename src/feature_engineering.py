import pandas as pd
import numpy as np

def load_data():
    train = pd.read_csv("data/raw/train.csv")
    store = pd.read_csv("data/raw/store.csv")
    
    df = train.merge(store, on="Store", how="left")
    df["Date"] = pd.to_datetime(df["Date"])
    
    # Remove closed days
    df = df[df["Open"] == 1]
    
    return df

def create_date_features(df):
    df["Year"] = df["Date"].dt.year
    df["Month"] = df["Date"].dt.month
    df["Day"] = df["Date"].dt.day
    df["WeekOfYear"] = df["Date"].dt.isocalendar().week.astype(int)
    df["DayOfWeek"] = df["Date"].dt.dayofweek
    df["IsWeekend"] = df["DayOfWeek"].isin([5, 6]).astype(int)
    
    return df

def create_promo_features(df):
    df["Promo2"] = df["Promo2"].fillna(0)
    df["PromoInterval"] = df["PromoInterval"].fillna("None")
    
    df["IsPromoMonth"] = 0
    
    for interval in df["PromoInterval"].unique():
        if interval != "None":
            months = interval.split(",")
            df.loc[
                (df["PromoInterval"] == interval) &
                (df["Date"].dt.strftime("%b").isin(months)),
                "IsPromoMonth"
            ] = 1
    
    return df

def create_competition_features(df):

    df["CompetitionDistance"] = df["CompetitionDistance"].fillna(
        df["CompetitionDistance"].median()
    )

    df["CompetitionOpenSinceYear"] = df["CompetitionOpenSinceYear"].fillna(0)
    df["CompetitionOpenSinceMonth"] = df["CompetitionOpenSinceMonth"].fillna(0)

    # Create competition open date
    df["CompetitionOpenSince"] = pd.to_datetime(
        dict(
            year=df["CompetitionOpenSinceYear"],
            month=df["CompetitionOpenSinceMonth"],
            day=1
        ),
        errors="coerce"
    )

    # Calculate months difference safely
    df["CompetitionOpenMonths"] = (
        (df["Date"].dt.year - df["CompetitionOpenSince"].dt.year) * 12 +
        (df["Date"].dt.month - df["CompetitionOpenSince"].dt.month)
    )

    df["CompetitionOpenMonths"] = df["CompetitionOpenMonths"].fillna(0)
    df["CompetitionOpenMonths"] = df["CompetitionOpenMonths"].clip(lower=0)

    return df


def create_lag_features(df):
    df = df.sort_values(["Store", "Date"])
    
    df["Lag_7"] = df.groupby("Store")["Sales"].shift(7)
    df["Lag_30"] = df.groupby("Store")["Sales"].shift(30)
    
    return df

def create_rolling_features(df):
    df["RollingMean_7"] = (
        df.groupby("Store")["Sales"]
        .shift(1)
        .rolling(7)
        .mean()
    )
    
    df["RollingStd_7"] = (
        df.groupby("Store")["Sales"]
        .shift(1)
        .rolling(7)
        .std()
    )
    
    return df

def finalize_data(df):
    df = df.dropna()
    return df

def prepare_features():
    df = load_data()
    df = create_date_features(df)
    df = create_promo_features(df)
    df = create_competition_features(df)
    df = create_lag_features(df)
    df = create_rolling_features(df)
    df = finalize_data(df)
    
    return df
