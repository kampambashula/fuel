import streamlit as st
import pandas as pd
import numpy as np
import plotly.graph_objects as go
from utils.data_loader import load_data
from utils.features import engineer_features
from utils.models import train_all_models
from utils.ontology import (compute_risk_scores, generate_narrative,
                             policy_implications, investor_insights)
from utils.plotting import gauge_chart

st.set_page_config(page_title="Policy & Investor Intelligence", page_icon="🏛", layout="wide")
st.title("🏛 Policy & Investor Intelligence Dashboard")

df_raw = load_data()
df_feat = engineer_features(df_raw)
risk_result = compute_risk_scores(df_raw)

# ── Executive Summary ──────────────────────────────────────────────────────────
st.subheader("📋 Executive Summary")
narrative = generate_narrative(df_raw, risk_result)
st.info(narrative)

# ── Risk Dashboard ─────────────────────────────────────────────────────────────
st.markdown("---")
st.subheader("🎯 Risk Dashboard")
cols = st.columns(5)
risk_icons = {"Currency": "💱", "Inflation": "📈", "Oil Supply": "🛢",
              "Geopolitical": "🌍", "Volatility": "⚡"}
for i, (risk_name, score) in enumerate(risk_result["scores"].items()):
    with cols[i]:
        st.plotly_chart(gauge_chart(score, f"{risk_icons[risk_name]} {risk_name}"),
                        use_container_width=True)
        st.markdown(f"<center>{risk_result['classifications'][risk_name]}</center>",
                    unsafe_allow_html=True)

# ── Policy Implications ────────────────────────────────────────────────────────
st.markdown("---")
st.subheader("🏛 Policy Implications")
implications = policy_implications(risk_result)

urgency_colors = {"High": "🔴", "Medium": "🟡", "Long-term": "🔵"}
for imp in implications:
    urgency_icon = urgency_colors.get(imp["urgency"], "⚪")
    with st.expander(f"{urgency_icon} {imp['category']} — {imp['finding']}"):
        st.markdown(f"**Urgency:** {imp['urgency']}")
        st.markdown(f"**Recommended Action:** {imp['action']}")

# ── Investor Insights ──────────────────────────────────────────────────────────
st.markdown("---")
st.subheader("💼 Investor Insights by Sector")
insights = investor_insights(df_raw, risk_result)

for ins in insights:
    with st.expander(f"📌 {ins['sector']} — {ins['assessment']}"):
        st.markdown(ins["detail"])
        st.markdown(f"**Strategic Recommendation:** {ins['recommendation']}")

# ── Scenario Simulation ────────────────────────────────────────────────────────
st.markdown("---")
st.subheader("🧪 Scenario Shock Simulation")
st.caption("Apply hypothetical shocks to assess updated predictions and risk profiles.")

c1, c2 = st.columns(2)
with c1:
    dollar_shock = st.slider("Dollar shock (%)", -30, 50, 0, step=5,
                              help="Simulates Kwacha depreciation/appreciation")
    brent_shock = st.slider("Brent crude shock (%)", -40, 60, 0, step=5,
                             help="Simulates global oil supply disruption")
with c2:
    inflation_shock = st.slider("Inflation shock (pp)", -5, 15, 0, step=1,
                                 help="Additional inflation points above baseline")

if st.button("⚡ Run Scenario Simulation", type="primary"):
    # Modified data
    df_scenario = df_raw.copy()
    df_scenario["Dollar"] = df_scenario["Dollar"] * (1 + dollar_shock / 100)
    df_scenario["Crude_oil_Brent"] = df_scenario["Crude_oil_Brent"] * (1 + brent_shock / 100)
    df_scenario["Crude_oil_Dubai"] = df_scenario["Crude_oil_Dubai"] * (1 + brent_shock / 100)
    df_scenario["Inflation"] = df_scenario["Inflation"] + inflation_shock

    scenario_risk = compute_risk_scores(df_scenario)
    shocks_dict = {"dollar_pct": dollar_shock, "brent_pct": brent_shock}
    scenario_narrative = generate_narrative(df_scenario, scenario_risk, shocks=shocks_dict)

    # ML prediction under scenario
    df_feat_s = engineer_features(df_scenario)
    results_p, trained_p, X_tr_p, X_te_p, y_tr_p, y_te_p = train_all_models(df_feat_s, "Petrol")
    results_d, trained_d, _, _, _, _ = train_all_models(df_feat_s, "Diesel")

    best_p = min(results_p, key=lambda k: results_p[k]["RMSE"])
    best_d = min(results_d, key=lambda k: results_d[k]["RMSE"])

    # Predict on scenario test set
    scenario_petrol = results_p[best_p]["preds"][-1]
    scenario_diesel = results_d[best_d]["preds"][-1]
    baseline_petrol = df_raw["Petrol"].iloc[-1]
    baseline_diesel = df_raw["Diesel"].iloc[-1]

    st.markdown("### 📊 Scenario Results")
    m1, m2, m3, m4 = st.columns(4)
    m1.metric("Petrol Forecast", f"ZMW {scenario_petrol:,.0f}",
              delta=f"{(scenario_petrol-baseline_petrol)/baseline_petrol*100:+.1f}%")
    m2.metric("Diesel Forecast", f"ZMW {scenario_diesel:,.0f}",
              delta=f"{(scenario_diesel-baseline_diesel)/baseline_diesel*100:+.1f}%")
    m3.metric("Currency Risk", f"{scenario_risk['scores']['Currency']:.0f}/100",
              delta=f"{scenario_risk['scores']['Currency']-risk_result['scores']['Currency']:+.0f}")
    m4.metric("Oil Supply Risk", f"{scenario_risk['scores']['Oil Supply']:.0f}/100",
              delta=f"{scenario_risk['scores']['Oil Supply']-risk_result['scores']['Oil Supply']:+.0f}")

    # Scenario narrative
    st.markdown("### 📝 Scenario Narrative")
    st.warning(scenario_narrative)

    # Risk comparison chart
    st.markdown("### 🔄 Baseline vs Scenario Risk Scores")
    risks = list(risk_result["scores"].keys())
    base_vals = list(risk_result["scores"].values())
    scen_vals = list(scenario_risk["scores"].values())

    fig = go.Figure()
    fig.add_trace(go.Bar(name="Baseline", x=risks, y=base_vals, marker_color="steelblue"))
    fig.add_trace(go.Bar(name="Scenario", x=risks, y=scen_vals, marker_color="tomato"))
    fig.update_layout(barmode="group", template="plotly_white", height=380,
                      title="Risk Score Comparison: Baseline vs Scenario",
                      yaxis_range=[0, 100])
    st.plotly_chart(fig, use_container_width=True)