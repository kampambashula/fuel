import pandas as pd
import streamlit as st

from utils.data_loader import load_panel
from utils import fuel_model as M
from utils.fuel_scenarios import run_scenario, preset_table, scenario_narrative
from utils.plotting import scenario_vs_baseline_chart, path_chart, SERIES

st.set_page_config(page_title="Fuel Shock Scenarios", page_icon="🎯", layout="wide")
st.title("🎯 Fuel Shock Scenarios: what does a fuel-price rise do to Zambia?")
st.markdown("""
Enter a pump-price adjustment and, optionally, accompanying oil and exchange-rate moves.
The model converts it into monthly effects on **inflation, food and transport prices,
economic activity and household staples**, relative to a no-change baseline.
""")

p = load_panel()

with st.sidebar:
    st.header("Scenario")
    preset = st.radio("Fuel-price adjustment", ["+5%", "+10%", "+20%", "Custom"], index=1, horizontal=True)
    shock = st.slider("Pump-price change (%)", 1.0, 50.0, 10.0, 0.5) if preset == "Custom" else float(preset[1:-1])
    fuel = st.selectbox("Applies to", ["Both", "Petrol", "Diesel"])
    pers_label = st.radio("Persistence", ["Typical (as after past ERB hikes)", "Permanent", "Reversed after…"])
    if pers_label.startswith("Typical"):
        persistence = "typical"
    elif pers_label == "Permanent":
        persistence = "permanent"
    else:
        persistence = st.slider("Months until reversal", 1, 11, 6)
    st.markdown("**Accompanying shocks** (optional)")
    fx = st.slider("Kwacha depreciation vs USD (%)", -20.0, 30.0, 0.0, 1.0)
    oil = st.slider("Brent oil price change (%)", -50.0, 80.0, 0.0, 5.0)
    method = st.radio("Estimator", ["Local projections", "VAR"],
                      help="VAR covers headline, food, transport and activity; other outcomes use local projections.")
    st.markdown("**Baseline**")
    anchor_opt = st.radio("Baseline anchor", ["Model (historical average)", "BoZ target midpoint (7%)"])
    anchor = 7.0 if anchor_opt.startswith("BoZ") else None

R = M.responses(fuel, "total", "up")
dec = M.decomposition(fuel)
V = M.var_results(fuel, True) if method == "VAR" else None
base = M.baseline(13, anchor)
kw = dict(decomposition=dec, method="VAR" if method == "VAR" else "LP", var=V)
res = run_scenario(R, p, shock, persistence, fx_pct=fx, oil_pct=oil, baseline=base, **kw)
S = res["summary"].set_index("key")

# ── Headline numbers ────────────────────────────────────────────────────────
c1, c2, c3, c4, c5 = st.columns(5)
c1.metric("Total pump-price change", f"{res['pump']['change_pct']:+.1f}%",
          f"Diesel → ZMW {res['pump']['diesel_new']:.2f}/L", delta_color="off")
if "headline" in S.index:
    c2.metric("Peak Δ annual inflation", f"{S.loc['headline', 'Peak effect']:+.2f} pp",
              f"month {int(S.loc['headline', 'Peak month'])}", delta_color="off")
    c3.metric("Price level after 12m", f"{S.loc['headline', 'Effect at 12m']:+.2f}%")
if "food" in S.index:
    c4.metric("Food prices after 12m", f"{S.loc['food', 'Effect at 12m']:+.2f}%")
if "activity" in S.index:
    c5.metric("Activity, peak", f"{S.loc['activity', 'Peak effect']:+.2f} s.d.")

st.info(scenario_narrative(res, shock, persistence))

# ── Inflation path ──────────────────────────────────────────────────────────
if "headline_vs_baseline" in res:
    st.plotly_chart(scenario_vs_baseline_chart(res["headline_vs_baseline"],
                                               "Annual headline inflation: baseline vs scenario"),
                    use_container_width=True)
    st.caption("The 90% band covers estimation uncertainty in the fuel effect, not baseline uncertainty "
               "(see the Inflation Forecast page for the baseline fan chart).")

# ── Channel paths ───────────────────────────────────────────────────────────
st.markdown("---")
st.subheader("🔀 Transmission channels: cumulative price-level effect")
paths = res["paths"]
cols = st.columns(3)
for i, (key, color) in enumerate([("transport", SERIES[0]), ("food", SERIES[1]), ("nonfood", SERIES[2])]):
    if key in paths:
        with cols[i]:
            st.plotly_chart(path_chart(paths[key], R["labels"][key], "% vs baseline", color=color),
                            use_container_width=True)
cols = st.columns(3)
for i, key in enumerate(["activity", "consumer_imports", "production_imports"]):
    if key in paths:
        with cols[i]:
            unit = "s.d. vs baseline" if key == "activity" else "% vs baseline"
            st.plotly_chart(path_chart(paths[key], R["labels"][key], unit, color=SERIES[3]),
                            use_container_width=True)

st.markdown("**Summary by outcome**")
summ = res["summary"].drop(columns="key")
st.dataframe(summ.style.format({c: "{:+.2f}" for c in ["Peak effect", "Effect at 12m", "90% low", "90% high"]}),
             use_container_width=True, hide_index=True)
st.caption("Peak effect: annual-inflation change in pp for CPI measures, level change for trade and activity. "
           "Effect at 12m: cumulative % change in the price level (s.d. for activity).")

# ── Households ──────────────────────────────────────────────────────────────
st.markdown("---")
st.subheader("🛒 Household staples: estimated price change after 12 months")
hh = res["household"]
if not hh.empty:
    cols = st.columns(len(hh))
    for col, (_, r) in zip(cols, hh.iterrows()):
        col.metric(r["Item"], f"ZMW {r['Latest price (ZMW)'] + r['Change (ZMW)']:.2f}",
                   f"{r['Change (ZMW)']:+.2f} ({r['Change at 12m (%)']:+.1f}%)", delta_color="inverse")
    st.dataframe(hh.style.format({"Latest price (ZMW)": "{:.2f}", "Change at 12m (%)": "{:+.1f}",
                                  "Change (ZMW)": "{:+.2f}"}), use_container_width=True, hide_index=True)
    st.caption("Based on ZamStats national average retail prices. Staple prices are driven mainly by harvests "
               "and drought; the fuel effect is estimated with wide uncertainty (see the 90% range).")

# ── Preset comparison ───────────────────────────────────────────────────────
st.markdown("---")
st.subheader("📋 Standard scenarios: +5%, +10%, +20%")
tbl = preset_table(R, p, (5, 10, 20), persistence, fx_pct=fx, oil_pct=oil, **kw)
st.dataframe(tbl.style.format({c: "{:+.2f}" for c in tbl.columns if c not in ("Fuel hike", "Peak month")}),
             use_container_width=True, hide_index=True)
st.download_button("Download scenario table (CSV)", tbl.to_csv(index=False).encode(),
                   "fuel_shock_scenarios.csv", "text/csv")

with st.expander("📘 How to read these numbers"):
    st.markdown(f"""
* **Total pump-price change** = your adjustment + oil pass-through ({dec['lr_oil']:.2f} × oil move)
  + FX pass-through ({dec['lr_fx']:.2f} × depreciation), estimated from the ERB pricing history.
* **Inflation effects** come from local projections estimated on pump-price *increases* since 2011,
  controlling for oil, the exchange rate, world maize prices and seasonality (see Fuel Shock Transmission).
* A kwacha depreciation also has a **direct** effect on inflation (imported goods), added separately.
* **Typical** persistence uses what historically followed a hike (about 40% of hikes were partly reversed within a year).
  **Permanent** assumes the new price holds. **Reversed after k months** removes the hike at month k.
* Annual-inflation effects fade after 12 months even if prices stay higher, because the base month catches up.
* Effects are relative to the baseline and add linearly; they do not include a monetary-policy reaction beyond
  what happened on average in the past.
""")
