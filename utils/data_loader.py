import pandas as pd
import streamlit as st

from utils.macro_data import build_panel

DATA_PATH = "data/fuel.csv"


@st.cache_data
def load_panel() -> pd.DataFrame:
    """Unified monthly macro panel (fuel, inflation, CPI divisions, prices, trade)."""
    return build_panel()


@st.cache_data
def load_data() -> pd.DataFrame:
    df = pd.read_csv(DATA_PATH, parse_dates=["Date"])
    df = df.sort_values("Date").reset_index(drop=True)
    # fuel.csv's Inflation column is interpolated; use official ZamStats/BoZ annual inflation
    official = load_panel()["Inflation"]
    month = df["Date"].dt.to_period("M").dt.to_timestamp()
    df["Inflation"] = month.map(official).fillna(df["Inflation"]).to_numpy()
    return df


@st.cache_data
def get_summary(df: pd.DataFrame) -> dict:
    return {
        "shape": df.shape,
        "dtypes": df.dtypes,
        "missing": df.isnull().sum(),
        "describe": df.describe(),
    }
