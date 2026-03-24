import streamlit as st
import pandas as pd
import plotly.graph_objects as go
from utils.data_loader import load_data
from utils.ontology import compute_risk_scores, generate_narrative
from utils.plotting import gauge_chart

st.set_page_config(page_title="Ontology Insights", page_icon="🧠", layout="wide")
st.title("🧠 Ontology-Based Economic Intelligence")

st.markdown("""
The **Ontology Engine** applies rule-based reasoning to the dataset to classify economic risks
and generate natural language insights — mimicking how an expert analyst would interpret the data.
""")

df = load_data()
risk_result = compute_risk_scores(df)

# ── Risk Score Gauges ──────────────────────────────────────────────────────────
st.subheader("🎯 Risk Score Dashboard")
cols = st.columns(5)
risk_icons = {
    "Currency": "💱",
    "Inflation": "📈",
    "Oil Supply": "🛢",
    "Geopolitical": "🌍",
    "Volatility": "⚡"
}
for i, (risk_name, score) in enumerate(risk_result["scores"].items()):
    with cols[i]:
        st.plotly_chart(gauge_chart(score, f"{risk_icons[risk_name]} {risk_name}"),
                        use_container_width=True)
        cls = risk_result["classifications"][risk_name]
        st.markdown(f"<center>{cls}</center>", unsafe_allow_html=True)

# ── Narrative ──────────────────────────────────────────────────────────────────
st.markdown("---")
st.subheader("📝 AI-Generated Market Narrative")
narrative = generate_narrative(df, risk_result)
st.markdown(narrative)

# ── Risk score table ───────────────────────────────────────────────────────────
st.markdown("---")
st.subheader("📊 Risk Score Breakdown")

risk_df = pd.DataFrame([
    {
        "Risk Category": risk_name,
        "Score (0–100)": score,
        "Classification": risk_result["classifications"][risk_name],
        "Description": {
            "Currency": "Based on USD/ZMW trend over last 6 months",
            "Inflation": "Based on average CPI inflation over last 6 months",
            "Oil Supply": "Based on Brent price trend and volatility",
            "Geopolitical": "Combined FX depreciation + Brent spike signal",
            "Volatility": "Based on Petrol price coefficient of variation",
        }[risk_name]
    }
    for risk_name, score in risk_result["scores"].items()
])
st.dataframe(risk_df, use_container_width=True)

# ── Historical risk evolution ──────────────────────────────────────────────────
st.markdown("---")
st.subheader("📅 Risk Score Evolution Over Time")
st.caption("Computed on a rolling 6-month window across the full dataset.")

rolling_scores = []
for i in range(6, len(df)):
    chunk = df.iloc[max(0, i-6):i]
    r = compute_risk_scores(chunk)
    rolling_scores.append({
        "Date": df["Date"].iloc[i],
        **r["scores"]
    })

rolling_df = pd.DataFrame(rolling_scores)

fig = go.Figure()
colors = ["steelblue", "orange", "green", "red", "purple"]
for j, risk in enumerate(["Currency", "Inflation", "Oil Supply", "Geopolitical", "Volatility"]):
    fig.add_trace(go.Scatter(x=rolling_df["Date"], y=rolling_df[risk],
                             name=risk, mode="lines",
                             line=dict(color=colors[j])))

fig.add_hrect(y0=67, y1=100, fillcolor="rgba(255,0,0,0.05)", line_width=0, annotation_text="High Risk Zone")
fig.add_hrect(y0=33, y1=67, fillcolor="rgba(255,200,0,0.05)", line_width=0, annotation_text="Medium Risk Zone")
fig.update_layout(title="Rolling Risk Scores (6-month window)",
                  template="plotly_white", height=450, yaxis_range=[0, 100],
                  legend=dict(orientation="h", yanchor="bottom", y=1.02))
st.plotly_chart(fig, use_container_width=True)

# ── Rule explanations ──────────────────────────────────────────────────────────
st.markdown("---")
with st.expander("🔧 Ontology Rule Definitions"):
    st.markdown("""
    | Risk | Rule Logic |
    |---|---|
    | **Currency Risk** | Score = 50 + (6-month Dollar % change × 3). Higher = weaker ZMW. |
    | **Inflation Risk** | Score = Average 6-month Inflation × 3.5. |
    | **Oil Supply Risk** | Score = 30 + (Brent CoV × 2) + Brent 6-month % change. |
    | **Geopolitical Risk** | Score = 30 + (Brent trend × 1.5) + (Dollar trend × 1.5). |
    | **Volatility Risk** | Score = 20 + (Petrol CoV × 5). |
    
    **Classifications:**
    - 🟢 Low: Score < 34
    - 🟡 Medium: Score 34–66
    - 🔴 High: Score ≥ 67
    """)