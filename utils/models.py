import numpy as np
import pandas as pd
import streamlit as st
from sklearn.linear_model import LinearRegression, Ridge, Lasso
from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor
from utils.features import time_split
from utils.evaluation import evaluate

try:
    from xgboost import XGBRegressor
    HAS_XGB = True
except ImportError:
    HAS_XGB = False

try:
    from lightgbm import LGBMRegressor
    HAS_LGB = True
except ImportError:
    HAS_LGB = False


def get_model_registry():
    models = {
        "Linear Regression": LinearRegression(),
        "Ridge Regression": Ridge(alpha=1.0),
        "Lasso Regression": Lasso(alpha=0.1),
        "Random Forest": RandomForestRegressor(n_estimators=100, random_state=42),
        "Gradient Boosting": GradientBoostingRegressor(n_estimators=100, random_state=42),
    }
    if HAS_XGB:
        models["XGBoost"] = XGBRegressor(n_estimators=100, random_state=42, verbosity=0)
    if HAS_LGB:
        models["LightGBM"] = LGBMRegressor(n_estimators=100, random_state=42, verbose=-1)
    return models


@st.cache_resource
def train_all_models(df, target="Petrol"):
    X_train, X_test, y_train, y_test = time_split(df, target)
    results = {}
    trained = {}
    for name, model in get_model_registry().items():
        model.fit(X_train, y_train)
        preds = model.predict(X_test)
        metrics = evaluate(y_test, preds)
        results[name] = {**metrics, "preds": preds, "y_test": y_test.values}
        trained[name] = model
    return results, trained, X_train, X_test, y_train, y_test


def get_feature_importance(model, feature_names):
    if hasattr(model, "feature_importances_"):
        return dict(zip(feature_names, model.feature_importances_))
    elif hasattr(model, "coef_"):
        return dict(zip(feature_names, np.abs(model.coef_)))
    return {}

@st.cache_resource
def train_all_models_full(df, target="Petrol"):
    """
    Train models on the FULL dataset (no train/test split)
    for final forecasting use.
    """
    from utils.features import get_feature_target

    X, y = get_feature_target(df, target)

    trained_models = {}
    for name, model in get_model_registry().items():
        model.fit(X, y)
        trained_models[name] = model

    return trained_models, X.columns.tolist()