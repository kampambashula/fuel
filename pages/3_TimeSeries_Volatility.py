import streamlit as st
import plotly.graph_objects as go
import pandas as pd
from utils.data_loader import load_data
from utils.plotting import volatility_chart

st.set_page_config(page_title="Time Series & Volatility", page_icon="⏱", layout="wide")
st.title("⏱ Time Series & Volatility Analysis")

df = load_data()

# ── Main volatility charts ─────────────────────────────────────────────────────
st.subheader("🛢 Petrol Price — Volatility & Key Events")
st.plotly_chart(volatility_chart(df, "Petrol"), use_container_width=True)

st.subheader("🛢 Diesel Price — Volatility & Key Events")
st.plotly_chart(volatility_chart(df, "Diesel"), use_container_width=True)

# ── Rolling statistics ─────────────────────────────────────────────────────────
st.markdown("---")
st.subheader("📊 Rolling Statistics")

col_sel = st.selectbox("Variable", ["Petrol", "Diesel", "Dollar", "Crude_oil_Brent"])
window = st.slider("Rolling window (months)", 2, 12, 3)

rolling_mean = df[col_sel].rolling(window).mean()
rolling_std = df[col_sel].rolling(window).std()

fig = go.Figure()
fig.add_trace(go.Scatter(x=df["Date"], y=df[col_sel], name="Actual",
                         line=dict(color="#1f77b4")))
fig.add_trace(go.Scatter(x=df["Date"], y=rolling_mean, name=f"{window}m Mean",
                         line=dict(color="#ff7f0e", dash="dot")))
fig.add_trace(go.Scatter(x=df["Date"], y=rolling_std, name=f"{window}m Std Dev",
                         line=dict(color="#2ca02c", dash="dash")))
fig.update_layout(template="plotly_white", height=420,
                  title=f"{col_sel}: Actual vs Rolling {window}-Month Statistics")
st.plotly_chart(fig, use_container_width=True)

# ── Rate of change ─────────────────────────────────────────────────────────────
st.markdown("---")
st.subheader("📉 Month-on-Month Price Changes")

df["Petrol_pct"] = df["Petrol"].pct_change() * 100
df["Diesel_pct"] = df["Diesel"].pct_change() * 100

fig2 = go.Figure()
fig2.add_trace(go.Bar(x=df["Date"], y=df["Petrol_pct"], name="Petrol %Δ",
                      marker_color=df["Petrol_pct"].apply(
                          lambda v: "#d62728" if v > 0 else "#2ca02c")))
fig2.update_layout(template="plotly_white", height=380,
                   title="Petrol Month-on-Month % Change",
                   yaxis_title="Change (%)")
st.plotly_chart(fig2, use_container_width=True)

# ── Key events table ───────────────────────────────────────────────────────────
st.markdown("---")
st.subheader("📋 Key Historical Events Affecting Zambia Fuel Prices")
events_df = pd.DataFrame([
    {"Period": "2014–2016", "Event": "Global Oil Price Crash", "Impact": "Brent fell from ~$115 to ~$30. ZMW depreciation limited consumer relief."},
    {"Period": "2016–2018", "Event": "Kwacha Stabilisation Attempts", "Impact": "Partial recovery but structural import dependency remained."},
    {"Period": "Mar–Jun 2020", "Event": "COVID-19 Pandemic", "Impact": "Demand shock. Brent collapsed to $26. ZMW weakened sharply."},
    {"Period": "Feb 2022", "Event": "Russia-Ukraine War", "Impact": "Brent surged to $123. Petrol hit record highs in Zambia."},
    {"Period": "2023–2024", "Event": "Post-War & IMF Program", "Impact": "Gradual stabilisation. Partial ZMW recovery, but inflation remained elevated."},
])
st.dataframe(events_df, use_container_width=True)