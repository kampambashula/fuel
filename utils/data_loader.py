import pandas as pd
import streamlit as st

DATA_PATH = "data/fuel.csv"

@st.cache_data
def load_data() -> pd.DataFrame:
    df = pd.read_csv(DATA_PATH, parse_dates=["Date"])
    df = df.sort_values("Date").reset_index(drop=True)
    return df

@st.cache_data
def get_summary(df: pd.DataFrame) -> dict:
    return {
        "shape": df.shape,
        "dtypes": df.dtypes,
        "missing": df.isnull().sum(),
        "describe": df.describe(),
    }