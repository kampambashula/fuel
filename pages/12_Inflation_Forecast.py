import pandas as pd
import plotly.express as px
import streamlit as st

from utils.data_loader import load_panel
from utils import fuel_model as M
from utils.inflation_forecast import ARX
from utils.plotting import fan_chart, SERIES

st.set_page_config(page_title="Inflation Forecast", page_icon="📉", layout="wide")
st.title("📉 Zambia Inflation Forecast")
st.markdown("""
Headline inflation is forecast with an **ARX model**: monthly inflation (m/m) on its own
lags, current and lagged pump-price changes, and month dummies. Forecasts are converted
to annual inflation anchored on the latest official rate; the bands come from 1,000
bootstrap simulations. The baseline assumes **no further pump-price change**, so fuel
scenarios can be layered on top of it.
""")

p = load_panel()
data = p.dropna(subset=["MoM_Headline", "Inflation"])
model = ARX().fit(data)

with st.sidebar:
    st.header("Baseline settings")
    anchor_opt = st.radio("Long-run anchor", ["Model (historical average)", "BoZ target midpoint (7%)", "Custom"],
                          help="The model reverts to the 2011–2026 average inflation rate unless anchored.")
    anchor = None
    if anchor_opt.startswith("BoZ"):
        anchor = 7.0
    elif anchor_opt == "Custom":
        anchor = st.slider("Long-run annual inflation (%)", 3.0, 20.0, 8.0, 0.5)
    years = st.slider("History to show (years)", 2, 15, 5)

fc = M.baseline(13, anchor)
hist = data["Inflation"].loc[data.index[-1] - pd.DateOffset(years=years):]

c1, c2, c3, c4 = st.columns(4)
c1.metric(f"Latest ({data.index[-1]:%b %Y})", f"{data['Inflation'].iloc[-1]:.1f}%")
c2.metric("In 6 months", f"{fc['yoy'].iloc[5]:.1f}%", f"{fc['yoy'].iloc[5] - data['Inflation'].iloc[-1]:+.1f} pp",
          delta_color="inverse")
c3.metric("In 12 months", f"{fc['yoy'].iloc[11]:.1f}%", f"{fc['yoy'].iloc[11] - data['Inflation'].iloc[-1]:+.1f} pp",
          delta_color="inverse")
c4.metric("Model long-run mean", f"{model.implied_annual_mean():.1f}%" if anchor is None else f"{anchor:.1f}% (anchored)")

st.plotly_chart(fan_chart(hist, fc.iloc[:12], "Annual headline inflation: actual and baseline forecast"),
                use_container_width=True)
if anchor is None:
    st.caption("Unanchored, the model reverts towards the 2011–2026 average (which includes the 2016 and "
               "2021–22 spikes). Use the sidebar to anchor the baseline to the BoZ 6–8% band.")

with st.expander("Forecast table"):
    show = fc.iloc[:12][["mom", "yoy", "yoy_p10", "yoy_p90"]].rename(columns={
        "mom": "m/m (%)", "yoy": "Annual (%)", "yoy_p10": "10th pct", "yoy_p90": "90th pct"})
    show.index = show.index.strftime("%b %Y")
    st.dataframe(show.round(2), use_container_width=True)

with st.expander("Model coefficients"):
    prm = model.params().rename("Coefficient").to_frame()
    st.dataframe(prm[~prm.index.str.startswith("m")].round(4), use_container_width=True)
    st.caption(f"Estimated on {model.nobs} months. Month-dummy coefficients are hidden. Long-run effect of a "
               f"1% pump-price rise on the monthly inflation path: {model.exog_long_run()['dl_Fuel']:.3f} pp "
               "(spread over the following months).")

# ── Backtest ────────────────────────────────────────────────────────────────
st.markdown("---")
st.subheader("🏁 Rolling-origin backtest (2019 onwards)")
st.markdown("""
Each quarter from 2019, models are re-estimated on data up to that point and forecast annual
inflation 1, 3, 6 and 12 months ahead. *ARX fuel (actual fuel path)* is given the pump prices
that actually happened, so it shows how much knowing the fuel outlook helps. The exchange rate
is left out of the main model because its effect is unstable across the 2015–16 and 2020–21
kwacha crises, which makes recursive forecasts worse (see the *fuel + FX* row).
""")
ml = st.multiselect("ML challengers (from the ML Training registry)",
                    ["Ridge Regression", "Gradient Boosting", "Random Forest", "Lasso Regression",
                     "Linear Regression", "XGBoost", "LightGBM"],
                    default=["Ridge Regression", "Gradient Boosting"])
board, fcs = M.backtest(tuple(ml))
pivot = board.pivot(index="Model", columns="Horizon (months)", values="RMSE")
pivot.columns = [f"RMSE {h}m" for h in pivot.columns]
pivot = pivot.sort_values(pivot.columns[-1])
st.dataframe(pivot.style.highlight_min(axis=0, color="#d4edda").format("{:.2f}"), use_container_width=True)
st.caption("RMSE in percentage points of annual inflation; lower is better. The 2020–22 kwacha "
           "depreciation and inflation surge to 24% dominate 12-month errors for every model.")

h_sel = st.select_slider("Show forecasts at horizon", options=[1, 3, 6, 12], value=6)
sub = fcs[fcs["h"] == h_sel].copy()
sub["target"] = [o + pd.DateOffset(months=h_sel) for o in sub["origin"]]
models = [m for m in ["Random walk", "Seasonal AR (no fuel/FX)", "ARX fuel (actual fuel path)"]
          if m in sub["model"].unique()]
plot = sub[sub["model"].isin(models)]
actual = data["Inflation"].loc["2019":].rename("value").reset_index().assign(model="Actual")
actual = actual.rename(columns={"Date": "target"})
fig = px.line(pd.concat([actual, plot.rename(columns={"forecast": "value"})[["target", "value", "model"]]]),
              x="target", y="value", color="model", markers=True, template="plotly_white",
              color_discrete_sequence=SERIES,
              title=f"{h_sel}-month-ahead forecasts vs actual annual inflation")
fig.update_layout(height=420, yaxis_title="Annual inflation (%)", xaxis_title="",
                  legend=dict(orientation="h", yanchor="bottom", y=1.02), hovermode="x unified")
st.plotly_chart(fig, use_container_width=True)
