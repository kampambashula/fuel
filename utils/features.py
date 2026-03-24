import pandas as pd
import streamlit as st

@st.cache_data
def engineer_features(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()

    # Lag features
    for col, lags in [("Petrol", [1, 2, 3]), ("Diesel", [1, 2, 3]),
                      ("Dollar", [1]), ("Crude_oil_Brent", [1])]:
        for lag in lags:
            short = "Brent" if col == "Crude_oil_Brent" else col
            df[f"{short}_lag_{lag}"] = df[col].shift(lag)

    # Rolling means
    for col, windows in [("Petrol", [3, 6]), ("Diesel", [3, 6]),
                         ("Dollar", [3]), ("Crude_oil_Brent", [3])]:
        short = "Brent" if col == "Crude_oil_Brent" else col
        for w in windows:
            df[f"{short}_ma_{w}"] = df[col].rolling(w).mean()

    # Pct change features
    df["Dollar_pct_change"] = df["Dollar"].pct_change() * 100
    df["Brent_pct_change"] = df["Crude_oil_Brent"].pct_change() * 100

    return df.dropna().reset_index(drop=True)

FEATURE_COLS = [
    "Dollar", "Crude_oil_Brent", "Crude_oil_Dubai", "Inflation",
    "Petrol_lag_1", "Petrol_lag_2", "Petrol_lag_3",
    "Diesel_lag_1", "Diesel_lag_2", "Diesel_lag_3",
    "Dollar_lag_1", "Brent_lag_1",
    "Petrol_ma_3", "Petrol_ma_6",
    "Diesel_ma_3", "Diesel_ma_6",
    "Dollar_ma_3", "Brent_ma_3",
    "Dollar_pct_change", "Brent_pct_change",
]

def get_feature_target(df: pd.DataFrame, target: str):
    available = [c for c in FEATURE_COLS if c in df.columns and c != target]
    X = df[available]
    y = df[target]
    return X, y

def time_split(df: pd.DataFrame, target: str, test_ratio: float = 0.2):
    X, y = get_feature_target(df, target)
    split = int(len(df) * (1 - test_ratio))
    return X.iloc[:split], X.iloc[split:], y.iloc[:split], y.iloc[split:]