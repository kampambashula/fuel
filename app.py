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
| 🗃 Macro Data Panel | Unified monthly panel: fuel, inflation, CPI divisions, staples, trade, activity proxy |
| 🔗 Fuel Shock Transmission | Isolates fuel shocks from oil & FX; size and timing of pass-through to inflation, food, transport, activity |
| 📉 Inflation Forecast | ARX inflation forecast with fan chart and rolling backtest |
| 🎯 Fuel Shock Scenarios | What a +5% / +10% / +20% fuel-price rise does to inflation, the economy and households |

---

### 📌 Key Features
- **Zambia-specific** modeling: USD/ZMW and Brent crude as primary drivers
- **Time-series aware** splits — no data leakage
- **ARIMA / SARIMA / SARIMAX** statistical models
- **7+ ML models** with feature importance
- **Ontology engine** for economic risk scoring
- **Scenario simulation** for policy analysis
- **Fuel Shock → Inflation & Economy model**: local projections + VAR estimate how pump-price
  changes pass through to headline, food and transport inflation, economic activity and staple prices

---
> 📁 Data sources: `data/fuel.csv` (pump prices, Brent & Dubai crude, USD/ZMW),
> `data/zambia_raw.csv` (BoZ/ZamStats inflation, copper, maize, interest rates) and
> `data/zamstats_clean.csv` (CPI by division, national average prices, trade).
> Inflation throughout the app uses the official ZamStats/BoZ series.
""")

st.sidebar.success("Select a page above to get started.")