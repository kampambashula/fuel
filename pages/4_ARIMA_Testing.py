import streamlit as st
import numpy as np
import plotly.graph_objects as go
from statsmodels.tsa.arima.model import ARIMA
from statsmodels.tsa.statespace.sarimax import SARIMAX
from statsmodels.tsa.stattools import acf, pacf
from utils.data_loader import load_data
from utils.evaluation import evaluate

from typing import cast
from statsmodels.tsa.arima.model import ARIMAResultsWrapper
from statsmodels.tsa.statespace.sarimax import SARIMAXResultsWrapper

st.set_page_config(page_title="ARIMA Testing", page_icon="🧠", layout="wide")
st.title("🧠 ARIMA / SARIMA / SARIMAX Testing")

df = load_data()

# ── Controls ───────────────────────────────────────────────────────────────────
col1, col2 = st.columns([1, 2])

with col1:
    target = st.selectbox("Target Variable", ["Petrol", "Diesel"])
    model_type = st.selectbox("Model Type", ["ARIMA", "SARIMA", "SARIMAX"])

    st.markdown("**ARIMA Orders (p, d, q)**")
    p = st.slider("p (AR order)", 0, 5, 1)
    d = st.slider("d (Differencing)", 0, 2, 1)
    q = st.slider("q (MA order)", 0, 5, 1)

    if model_type in ["SARIMA", "SARIMAX"]:
        st.markdown("**Seasonal Orders (P, D, Q, s)**")
        P = st.slider("P", 0, 2, 1)
        D = st.slider("D", 0, 1, 0)
        Q = st.slider("Q", 0, 2, 1)
        s = st.selectbox("Seasonal Period (s)", [12, 4, 6], index=0)

    forecast_periods = st.slider("Forecast horizon (months)", 1, 12, 3)

# ── ACF / PACF ─────────────────────────────────────────────────────────────────
with col2:
    series = df[target].dropna()
    n_lags = min(24, len(series) // 2 - 1)

    acf_vals = acf(series, nlags=n_lags, fft=True)
    pacf_vals = pacf(series, nlags=n_lags)

    fig_acf = go.Figure()
    lags = list(range(len(acf_vals)))

    fig_acf.add_trace(go.Bar(x=lags, y=acf_vals))
    conf = 1.96 / np.sqrt(len(series))

    fig_acf.add_hline(y=conf, line_dash="dot")
    fig_acf.add_hline(y=-conf, line_dash="dot")

    fig_acf.update_layout(title=f"ACF — {target}", template="plotly_white", height=280)
    st.plotly_chart(fig_acf, use_container_width=True)

    fig_pacf = go.Figure()
    fig_pacf.add_trace(go.Bar(x=lags[:len(pacf_vals)], y=pacf_vals))

    fig_pacf.add_hline(y=conf, line_dash="dot")
    fig_pacf.add_hline(y=-conf, line_dash="dot")

    fig_pacf.update_layout(title=f"PACF — {target}", template="plotly_white", height=280)
    st.plotly_chart(fig_pacf, use_container_width=True)

# ── Fit model ──────────────────────────────────────────────────────────────────
st.markdown("---")

if st.button("▶ Fit Model", type="primary"):

    train_size = int(len(df) * 0.8)

    train_series = df[target].iloc[:train_size]
    test_series = df[target].iloc[train_size:]

    with st.spinner("Fitting model..."):

        try:
            if model_type == "ARIMA":
                model = ARIMA(train_series, order=(p, d, q))

            elif model_type == "SARIMA":
                model = SARIMAX(
                    train_series,
                    order=(p, d, q),
                    seasonal_order=(P, D, Q, s)
                )

            else:  # SARIMAX
                exog_cols = ["Dollar", "Crude_oil_Brent", "Inflation"]
                exog_train = df[exog_cols].iloc[:train_size]
                exog_test = df[exog_cols].iloc[train_size:]

                model = SARIMAX(
                    train_series,
                    exog=exog_train,
                    order=(p, d, q),
                    seasonal_order=(P, D, Q, s)
                )

            # ✅ Fit WITHOUT disp
            fitted = model.fit()

            # ✅ Cast to correct wrapper type (fixes Pylance errors)
            if model_type == "ARIMA":
                fitted = cast(ARIMAResultsWrapper, fitted)
            else:
                fitted = cast(SARIMAXResultsWrapper, fitted)

            # Residuals
            resid = fitted.resid

            # Forecast
            if model_type == "SARIMAX":
                forecast_result = fitted.get_forecast(
                    steps=len(test_series),
                    exog=exog_test
                )
            else:
                forecast_result = fitted.get_forecast(steps=len(test_series))

            preds = forecast_result.predicted_mean
            conf_int = forecast_result.conf_int()

            metrics = evaluate(test_series.values, preds.values)

            # ── Metrics ────────────────────────────────────────────────────────
            c1, c2, c3 = st.columns(3)
            c1.metric("RMSE", f"{metrics['RMSE']:,.0f}")
            c2.metric("MAE", f"{metrics['MAE']:,.0f}")
            c3.metric("R²", f"{metrics['R2']:.4f}")

            # ── Forecast chart ─────────────────────────────────────────────────
            fig = go.Figure()

            fig.add_trace(go.Scatter(
                x=df["Date"].iloc[:train_size],
                y=train_series,
                name="Train"
            ))

            fig.add_trace(go.Scatter(
                x=df["Date"].iloc[train_size:],
                y=test_series,
                name="Actual"
            ))

            fig.add_trace(go.Scatter(
                x=df["Date"].iloc[train_size:],
                y=preds,
                name="Forecast",
                line=dict(dash="dash")
            ))

            fig.add_trace(go.Scatter(
                x=list(df["Date"].iloc[train_size:]) + list(df["Date"].iloc[train_size:][::-1]),
                y=list(conf_int.iloc[:, 1]) + list(conf_int.iloc[:, 0][::-1]),
                fill="toself",
                name="95% CI",
                opacity=0.2
            ))

            fig.update_layout(
                title=f"{model_type} Forecast — {target}",
                template="plotly_white",
                height=420
            )

            st.plotly_chart(fig, use_container_width=True)

            # ── Residual diagnostics ───────────────────────────────────────────
            st.subheader("🔍 Residual Diagnostics")

            c_r1, c_r2 = st.columns(2)

            fig_resid = go.Figure()
            fig_resid.add_trace(go.Scatter(y=resid))
            fig_resid.add_hline(y=0, line_dash="dot")
            fig_resid.update_layout(title="Residuals")

            c_r1.plotly_chart(fig_resid, use_container_width=True)

            import plotly.express as px
            fig_hist = px.histogram(x=resid, nbins=30, title="Residual Distribution")
            c_r2.plotly_chart(fig_hist, use_container_width=True)

            # ── Summary ────────────────────────────────────────────────────────
            with st.expander("📋 Model Summary"):
                st.text(str(fitted.summary()))

        except Exception as e:
            st.error(f"Model fitting failed: {e}")