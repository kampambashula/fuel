import streamlit as st
import pandas as pd
import numpy as np
import plotly.graph_objects as go

from statsmodels.tsa.statespace.sarimax import SARIMAX

from utils.data_loader import load_data
from utils.features import engineer_features, FEATURE_COLS
from utils.models import train_all_models, train_all_models_full

st.set_page_config(page_title="Prediction", page_icon="🔮", layout="wide")
st.title("🔮 Fuel Price Prediction & Scenario Analysis")

# ── Load data ────────────────────────────────────────────────────────────────
df_raw = load_data()
df = engineer_features(df_raw)

target = st.selectbox("Target Variable", ["Petrol", "Diesel"])

# ── Train models ─────────────────────────────────────────────────────────────
results, trained_models_eval, X_train, X_test, y_train, y_test = train_all_models(df, target)
trained_models_full, full_feature_cols = train_all_models_full(df, target)

# ── Model list ───────────────────────────────────────────────────────────────
eval_model_names = list(results.keys())
full_model_names = list(trained_models_full.keys())

common_models = list(set(eval_model_names) & set(full_model_names))
common_models.append("SARIMAX")  # add SARIMAX explicitly

selected_models = st.multiselect(
    "Select Models to Compare",
    common_models,
    default=common_models[:min(3, len(common_models))]
)

if len(selected_models) == 0:
    st.warning("Select at least one model.")
    st.stop()

# ── Scenario inputs ──────────────────────────────────────────────────────────
st.markdown("---")
st.subheader("🎛 Scenario Inputs")

last_row = df.iloc[-1]

col1, col2 = st.columns(2)

with col1:
    dollar = st.number_input("Dollar (USD/ZMW)", value=float(last_row["Dollar"]), min_value=1.0, step=0.5)
    brent = st.number_input("Crude Oil Brent ($/bbl)", value=float(last_row["Crude_oil_Brent"]), min_value=10.0, step=1.0)

with col2:
    dubai = st.number_input("Crude Oil Dubai ($/bbl)", value=float(last_row["Crude_oil_Dubai"]), min_value=10.0, step=1.0)
    inflation = st.number_input("Inflation (%)", value=float(last_row["Inflation"]), min_value=0.0, step=0.5)

# ── Feature builder ──────────────────────────────────────────────────────────
def build_input_row(df, dollar, brent, dubai, inflation):
    row = {
        "Dollar": dollar,
        "Crude_oil_Brent": brent,
        "Crude_oil_Dubai": dubai,
        "Inflation": inflation
    }

    last = df.iloc[-1]

    for col in FEATURE_COLS:
        if col not in row and col in df.columns:
            row[col] = last[col]

    available = [c for c in FEATURE_COLS if c in row and c != target]

    return pd.DataFrame([{c: row[c] for c in available}])

# ── Prediction + Comparison ──────────────────────────────────────────────────
if st.button("🔮 Predict & Compare Models", type="primary"):

    X_input = build_input_row(df, dollar, brent, dubai, inflation)

    predictions = {}

    # ── ML MODELS ────────────────────────────────────────────────────────────
    for model_name in selected_models:

        if model_name == "SARIMAX":
            continue

        model = trained_models_full[model_name]

        X_model = X_input.copy()

        for c in full_feature_cols:
            if c not in X_model.columns:
                X_model[c] = 0

        X_model = X_model[full_feature_cols]

        pred = model.predict(X_model)[0]
        predictions[model_name] = pred

    # ── SARIMAX MODEL ────────────────────────────────────────────────────────
    if "SARIMAX" in selected_models:

        exog_cols = ["Dollar", "Crude_oil_Brent", "Crude_oil_Dubai", "Inflation"]

        sarimax_model = SARIMAX(
            df[target],
            exog=df[exog_cols],
            order=(1, 1, 1),
            seasonal_order=(1, 0, 1, 12)
        )

        sarimax_fitted = sarimax_model.fit(disp=False)

        # Safe handling (runtime + IDE safe)
        if isinstance(sarimax_fitted, tuple):
            sarimax_fitted = sarimax_fitted[0]

        next_exog = pd.DataFrame([{
            "Dollar": dollar,
            "Crude_oil_Brent": brent,
            "Crude_oil_Dubai": dubai,
            "Inflation": inflation
        }])

        sarimax_forecast = sarimax_fitted.get_forecast(steps=1, exog=next_exog) # type: ignore
        sarimax_pred = sarimax_forecast.predicted_mean.iloc[0]

        predictions["SARIMAX"] = sarimax_pred

    # ── Results Table ───────────────────────────────────────────────────────
    st.subheader("📊 Model Comparison")

    comp_df = pd.DataFrame({
        "Model": list(predictions.keys()),
        "Prediction (ZMW)": list(predictions.values())
    }).sort_values(by="Prediction (ZMW)")

    st.dataframe(comp_df, use_container_width=True)

    # ── Summary Metrics ─────────────────────────────────────────────────────
    st.markdown("### 📌 Summary")

    preds = np.array(list(predictions.values()))

    col1, col2, col3 = st.columns(3)

    col1.metric("Min Prediction", f"{preds.min():,.2f}")
    col2.metric("Max Prediction", f"{preds.max():,.2f}")
    col3.metric("Spread", f"{preds.max() - preds.min():,.2f}")

    # ── Bar Chart ────────────────────────────────────────────────────────────
    st.subheader("📈 Predictions by Model")

    fig = go.Figure()

    fig.add_trace(go.Bar(
        x=list(predictions.keys()),
        y=list(predictions.values())
    ))

    fig.update_layout(
        title=f"{target} Predictions Comparison",
        template="plotly_white",
        height=450
    )

    st.plotly_chart(fig, use_container_width=True)

    # ── Actual vs Predictions ───────────────────────────────────────────────
    st.subheader("📉 Actual vs Predictions")

    last_actual = df[target].iloc[-1]

    fig2 = go.Figure()

    fig2.add_trace(go.Bar(
        x=["Actual"] + list(predictions.keys()),
        y=[last_actual] + list(predictions.values())
    ))

    fig2.update_layout(
        template="plotly_white",
        height=450
    )

    st.plotly_chart(fig2, use_container_width=True)