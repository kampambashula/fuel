import streamlit as st
import plotly.graph_objects as go
from utils.data_loader import load_data
from utils.plotting import line_chart, scatter_chart

st.set_page_config(page_title="Exploratory Analysis", page_icon="📈", layout="wide")
st.title("📈 Exploratory Analysis")

df = load_data()

# ── Moving averages ────────────────────────────────────────────────────────────
for col in ["Petrol", "Diesel", "Dollar", "Crude_oil_Brent", "Crude_oil_Dubai", "Inflation"]:
    df[f"{col}_ma3"] = df[col].rolling(3).mean()
    df[f"{col}_ma6"] = df[col].rolling(6).mean()

# ── Time Series ────────────────────────────────────────────────────────────────
st.subheader("⏱ Time Series with Moving Averages")

selected = st.multiselect(
    "Select variables to plot",
    ["Petrol", "Diesel", "Dollar", "Crude_oil_Brent", "Crude_oil_Dubai", "Inflation"],
    default=["Petrol", "Diesel"]
)

ma_toggle = st.checkbox("Show Moving Averages (3 & 6 month)", value=True)

if selected:
    fig = go.Figure()
    colors = ["#1f77b4", "#ff7f0e", "#2ca02c", "#d62728", "#9467bd", "#8c564b"]
    for i, col in enumerate(selected):
        c = colors[i % len(colors)]
        fig.add_trace(go.Scatter(x=df["Date"], y=df[col], name=col,
                                 mode="lines", line=dict(color=c)))
        if ma_toggle:
            fig.add_trace(go.Scatter(x=df["Date"], y=df[f"{col}_ma3"],
                                     name=f"{col} MA3", mode="lines",
                                     line=dict(color=c, dash="dot"), opacity=0.7))
            fig.add_trace(go.Scatter(x=df["Date"], y=df[f"{col}_ma6"],
                                     name=f"{col} MA6", mode="lines",
                                     line=dict(color=c, dash="dash"), opacity=0.5))
    fig.update_layout(template="plotly_white", height=480,
                      legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1))
    st.plotly_chart(fig, use_container_width=True)

st.markdown("---")

# ── Scatter analysis ───────────────────────────────────────────────────────────
st.subheader("🔗 Scatter Analysis")

scatter_pairs = [
    ("Dollar", "Petrol"),
    ("Crude_oil_Brent", "Petrol"),
    ("Dollar", "Diesel"),
    ("Crude_oil_Brent", "Diesel"),
]

cols = st.columns(2)
for idx, (x_col, y_col) in enumerate(scatter_pairs):
    fig = scatter_chart(df, x_col, y_col, title=f"{y_col} vs {x_col}")
    cols[idx % 2].plotly_chart(fig, use_container_width=True)

st.markdown("---")
st.subheader("📊 Distribution Analysis")

dist_col = st.selectbox("Select variable", ["Petrol", "Diesel", "Dollar", "Crude_oil_Brent", "Inflation"])

import plotly.express as px
fig_hist = px.histogram(df, x=dist_col, nbins=30, marginal="box",
                        title=f"Distribution of {dist_col}",
                        template="plotly_white", color_discrete_sequence=["steelblue"])
st.plotly_chart(fig_hist, use_container_width=True)