import streamlit as st

st.set_page_config(
    page_title="🇿🇲 Zambia Fuel Price Intelligence",
    page_icon="⛽",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.title("⛽ Zambia Fuel Price Intelligence Platform")
st.markdown("""
Welcome to the **Zambia Fuel Price Intelligence Platform** — a production-grade analytical and 
predictive system for understanding, forecasting, and interpreting fuel price dynamics in Zambia.

---

### 🗂 Navigation Guide

| Page | Description |
|---|---|
| 📊 Data Overview | Dataset summary, statistics, missing values, correlations |
| 📈 Exploratory Analysis | Time series plots, moving averages, scatter analysis |
| ⏱ Time Series & Volatility | Volatility bands, event annotations, structural breaks |
| 🧠 ARIMA Testing | ARIMA/SARIMA modelling with ACF/PACF diagnostics |
| 🤖 ML Training | Train 7+ ML models with time-based splits |
| 🏆 Model Comparison | Leaderboard across all models |
| 🔮 Prediction | Scenario-based fuel price forecasting |
| 🧠 Ontology Insights | Rule-based economic risk intelligence |
| 🏛 Policy & Investor Intelligence | Executive dashboard for decision-makers |

---

### 📌 Key Features
- **Zambia-specific** modeling: USD/ZMW and Brent crude as primary drivers
- **Time-series aware** splits — no data leakage
- **ARIMA / SARIMA / SARIMAX** statistical models
- **7+ ML models** with feature importance
- **Ontology engine** for economic risk scoring
- **Scenario simulation** for policy analysis

---
> 📁 Data source: `data/fuel.csv` — monthly observations with Date, Dollar (USD/ZMW), 
> Crude Oil (Brent & Dubai), Petrol, Diesel, and Inflation.
""")

st.sidebar.success("Select a page above to get started.")