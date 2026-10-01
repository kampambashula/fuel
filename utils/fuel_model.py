"""Cached entry points for the Fuel Shock -> Inflation & Economy pages.

Estimation is deterministic, so results are cached per parameter set and shared
across pages.
"""
import streamlit as st

from utils.data_loader import load_panel
from utils import transmission as T
from utils import inflation_forecast as F


@st.cache_data(show_spinner="Estimating fuel pass-through…")
def responses(fuel: str = "Both", shock_type: str = "total", direction: str = "up"):
    return T.estimate_responses(load_panel(), fuel, shock_type, None if direction == "both" else direction)


@st.cache_data
def decomposition(fuel: str = "Both"):
    return T.decompose_fuel(load_panel(), fuel)


@st.cache_data(show_spinner="Estimating VAR…")
def var_results(fuel: str = "Both", include_activity: bool = True):
    return T.run_var(load_panel(), fuel, include_activity)


@st.cache_data
def asymmetry(fuel: str = "Both", outcome: str = "headline"):
    return T.asymmetry_test(load_panel(), fuel, outcome)


@st.cache_data
def baseline(h: int = 13, anchor: float = None):
    return F.baseline_forecast(load_panel(), h=h, anchor=anchor)


@st.cache_data(show_spinner="Running rolling-origin backtest…")
def backtest(ml_models: tuple = ("Ridge Regression", "Gradient Boosting")):
    return F.backtest(load_panel(), ml_models=ml_models)
