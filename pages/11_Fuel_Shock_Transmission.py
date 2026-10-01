import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from utils.data_loader import load_panel
from utils import fuel_model as M
from utils.transmission import CPI_KEYS, HOUSEHOLD_OUTCOMES
from utils.plotting import irf_chart, multi_irf_chart, stacked_share_chart, SERIES

st.set_page_config(page_title="Fuel Shock Transmission", page_icon="🔗", layout="wide")
st.title("🔗 Fuel Shock Transmission: how pump prices reach inflation and the economy")

p = load_panel()

with st.sidebar:
    st.header("Model settings")
    fuel = st.selectbox("Fuel price", ["Both", "Petrol", "Diesel"],
                        help="'Both' = average of petrol and diesel pump prices")
    shock_label = st.radio("Shock identification", ["Total pump-price change (net of oil & FX)",
                                                    "Domestic shock only (policy/tax/margin residual)"])
    shock_type = "total" if shock_label.startswith("Total") else "domestic"
    dir_label = st.radio("Direction", ["Price increases", "Price decreases", "Symmetric (both)"])
    direction = {"Price increases": "up", "Price decreases": "down"}.get(dir_label, "both")
    reading = st.radio("Reading", ["Typical hike (historical persistence)", "Sustained hike (never reversed)"])
    mode = "typical" if reading.startswith("Typical") else "sustained"

R = M.responses(fuel, shock_type, direction)
dec = M.decomposition(fuel)

# ── 1. Isolating the fuel shock ────────────────────────────────────────────
st.subheader("1️⃣ Isolating the fuel shock from oil and exchange-rate movements")
st.markdown("""
Pump prices are set monthly by the ERB using an import-parity formula, so part of every
change simply passes through world oil prices and the kwacha. We regress the monthly
pump-price change on current and 6 lags of Brent and USD/ZMW changes. The **fitted part**
is the cost-driven component; the **residual** is the domestic shock (taxes, subsidy
removal, margins, timing of ERB reviews).
""")
c1, c2, c3, c4 = st.columns(4)
c1.metric("Explained by oil + FX (R²)", f"{dec['r2']:.0%}")
c2.metric("Domestic share of variance", f"{dec['share_domestic_var']:.0%}")
c3.metric("Oil → pump pass-through", f"{dec['lr_oil']:.2f}", f"± {1.645 * dec['lr_oil_se']:.2f} (90%)",
          delta_color="off")
c4.metric("FX → pump pass-through", f"{dec['lr_fx']:.2f}", f"± {1.645 * dec['lr_fx_se']:.2f} (90%)",
          delta_color="off")
comp = dec["components"]
fig = go.Figure()
fig.add_trace(go.Bar(x=comp.index, y=comp["cost_driven"], name="Cost-driven (oil & FX)",
                     marker_color=SERIES[0], hovertemplate="%{x|%b %Y}: %{y:.1f}%<extra></extra>"))
fig.add_trace(go.Bar(x=comp.index, y=comp["domestic"], name="Domestic shock",
                     marker_color=SERIES[1], hovertemplate="%{x|%b %Y}: %{y:.1f}%<extra></extra>"))
fig.update_layout(barmode="relative", template="plotly_white", height=380, hovermode="x unified",
                  title="Monthly pump-price change decomposed (log %)",
                  legend=dict(orientation="h", yanchor="bottom", y=1.02), margin=dict(t=70, b=30))
st.plotly_chart(fig, use_container_width=True)
st.caption("Most month-to-month pump-price variation in Zambia is domestic (policy timing, taxes, "
           "margins) rather than a mechanical response to oil and the kwacha. That variation is what "
           "identifies the fuel effect separately from oil and FX.")

# ── 2. Pass-through summary ────────────────────────────────────────────────
st.markdown("---")
st.subheader("2️⃣ Size and timing of pass-through")
summ = M.T.pass_through_summary(R, mode)
summ_cpi = summ[summ["Outcome"].isin([R["labels"][k] for k in CPI_KEYS if k in R["labels"]])]
hl = summ.set_index("Outcome").loc["Headline CPI"]
cum_col = [c for c in summ.columns if c.startswith("Cumulative")][0]
c1, c2, c3 = st.columns(3)
c1.metric("Headline CPI after 12 months", f"{hl[cum_col]:+.3f}% per 1%",
          f"= {hl[cum_col] * 10:+.2f}% for a 10% hike", delta_color="off")
c2.metric("Peak headline effect", f"{hl['Peak']:+.3f}%", f"month {int(hl['Peak month'])}", delta_color="off")
c3.metric("Months to half of 12m effect", f"{hl['Months to half effect']:.0f}")
fmt = {"Impact (h=0)": "{:+.3f}", cum_col: "{:+.3f}", "Peak": "{:+.3f}"}
st.dataframe(summ.style.format(fmt), use_container_width=True, hide_index=True)
st.caption("Elasticities: % change in the outcome per 1% pump-price change (activity in s.d.). "
           "'Significant' tests the cumulative effect at 12 months at the 90% level. Survey-based "
           "household prices and short CPI-division series (from 2016) are noisy; read them with their bands.")

# ── 3. Response paths ──────────────────────────────────────────────────────
st.markdown("---")
st.subheader("3️⃣ Response paths (local projections)")
cpi_tabs = st.tabs(["Headline", "Food", "Transport", "Non-food", "Housing & fuels"])
for tab, key in zip(cpi_tabs, ["headline", "food", "transport", "nonfood", "housing_fuels"]):
    with tab:
        if key in R[mode]:
            st.plotly_chart(irf_chart(R[mode][key], f"{R['labels'][key]}: cumulative response",
                                      color=SERIES[0]), use_container_width=True)

st.markdown("#### Wider economy")
c1, c2 = st.columns(2)
with c1:
    if "activity" in R[mode]:
        st.plotly_chart(irf_chart(R[mode]["activity"], "Activity index", "s.d. per 1% fuel increase",
                                  color=SERIES[2]), use_container_width=True)
with c2:
    imp_key = st.selectbox("Trade proxy", ["consumer_imports", "production_imports"],
                           format_func=lambda k: R["labels"].get(k, k))
    if imp_key in R[mode]:
        st.plotly_chart(irf_chart(R[mode][imp_key], R["labels"][imp_key], color=SERIES[2]),
                        use_container_width=True)

st.markdown("#### Household staples (ZamStats national average prices)")
hh_keys = [k for k in HOUSEHOLD_OUTCOMES if k in R[mode]]
if hh_keys:
    item = st.selectbox("Item", hh_keys, format_func=lambda k: R["labels"][k])
    st.plotly_chart(irf_chart(R[mode][item], R["labels"][item], color=SERIES[3]), use_container_width=True)

# ── 4. Asymmetry ───────────────────────────────────────────────────────────
st.markdown("---")
st.subheader("4️⃣ Do increases and decreases pass through equally?")
asy = M.asymmetry(fuel, "headline")
# a 1% cut is a shock of -1, so its effect is -beta_neg
curves = {"After a 1% hike": pd.DataFrame({"h": asy["h"], "beta": asy["beta_pos"]}),
          "After a 1% cut": pd.DataFrame({"h": asy["h"], "beta": -asy["beta_neg"]})}
st.plotly_chart(multi_irf_chart(curves, "Headline CPI response: hikes vs cuts", "% change in CPI"),
                use_container_width=True)
st.markdown("""
Pump-price **increases** raise the CPI and the effect persists; **cuts do not lower it**
(prices are sticky downwards, and historically cuts coincided with kwacha weakness).
Scenario estimates therefore use responses estimated from increases only.
""")

# ── 5. VAR cross-check ─────────────────────────────────────────────────────
st.markdown("---")
st.subheader("5️⃣ Cross-check: recursive VAR and variance decomposition")
inc_act = st.checkbox("Include activity index in VAR (shortens sample to 2017+)", value=True)
V = M.var_results(fuel, inc_act)
st.caption(f"Cholesky order: {' → '.join(V['names'])}. Lags (AIC): {V['lags']}. "
           f"Sample: {V['start']:%b %Y} – {V['end']:%b %Y} ({V['nobs']} months).")
c1, c2 = st.columns(2)
with c1:
    compare = {}
    for key, col in [("headline", "Headline CPI"), ("food", "Food CPI"), ("transport", "Transport CPI")]:
        compare[f"{col} (VAR)"] = pd.DataFrame({"h": V["cum_irf"].index, "beta": V["cum_irf"][col]})
    st.plotly_chart(multi_irf_chart(compare, "VAR: cumulative response to a 1% pump-price shock"),
                    use_container_width=True)
with c2:
    fevd = V["fevd"]["Headline CPI"]  # row i = (i+1)-month-ahead forecast error
    st.plotly_chart(stacked_share_chart(fevd.iloc[[0, 2, 5, 11, 17]].rename(index=lambda i: f"{i + 1}m"),
                                        "What drives headline inflation surprises?"),
                    use_container_width=True)
fuel_share = V["fevd"]["Headline CPI"]["Pump price"].iloc[11]
fx_share = V["fevd"]["Headline CPI"]["Exchange rate"].iloc[11]
st.markdown(f"At a 12-month horizon, pump-price shocks explain **{fuel_share:.0%}** of headline "
            f"inflation forecast errors, compared with **{fx_share:.0%}** for the exchange rate. "
            "Fuel is a visible but second-order inflation driver; the kwacha and food dominate.")

with st.expander("📘 Methodology"):
    st.markdown("""
**Local projections (Jordà 2005).** For each horizon *h* = 0…18 months:
`100·[ln y(t+h) − ln y(t−1)] = β_h · fuel_shock(t) + controls + ε`.
Controls: lags of the shock and the outcome, current and lagged changes in USD/ZMW, Brent and
world maize prices, and month dummies. Newey-West standard errors. Long series (from 2011) use
3 lags; shorter series (CPI divisions, prices, trade from 2016) use 1.

**Typical vs sustained.** Historically about 40% of a pump-price hike is reversed within a year.
*Typical* responses include that reversal; *sustained* responses divide by the pump price's own
response path (an LP-IV ratio), giving the effect of a hike that is never reversed.

**Domestic shock.** Optional: use only the residual of pump-price changes after removing the
oil/FX formula component, so identification comes purely from policy-driven variation.

**VAR.** Recursive identification with oil and FX ordered before fuel (fuel reacts to them
within the month, not vice versa), then transport, food, headline CPI and activity.
Bands are from a 200-draw residual bootstrap.
""")
