import streamlit as st
import pandas as pd
import plotly.graph_objects as go
import plotly.express as px
from utils.data_loader import load_data
from utils.features import engineer_features
from utils.models import train_all_models

st.set_page_config(page_title="Model Comparison", page_icon="🏆", layout="wide")
st.title("🏆 Model Comparison")

df_raw = load_data()
df = engineer_features(df_raw)

target = st.selectbox("Target Variable", ["Petrol", "Diesel"])

with st.spinner("Loading model results..."):
    results, trained_models, X_train, X_test, y_train, y_test = train_all_models(df, target)

# ── Summary table ──────────────────────────────────────────────────────────────
rows = [{"Model": n, "RMSE": r["RMSE"], "MAE": r["MAE"], "R²": r["R2"]}
        for n, r in results.items()]
summary_df = pd.DataFrame(rows).sort_values("RMSE").reset_index(drop=True)
summary_df["Rank"] = range(1, len(summary_df) + 1)

st.subheader("📊 Performance Leaderboard")
st.dataframe(
    summary_df[["Rank", "Model", "RMSE", "MAE", "R²"]]
    .style.highlight_min(subset=["RMSE", "MAE"], color="#c8e6c9")
          .highlight_max(subset=["R²"], color="#c8e6c9"),
    use_container_width=True
)

best = summary_df.iloc[0]
st.success(f"🥇 Best Model: **{best['Model']}** — RMSE: {best['RMSE']:,.0f} | MAE: {best['MAE']:,.0f} | R²: {best['R2']:.4f}")

# ── Bar chart comparison ───────────────────────────────────────────────────────
st.markdown("---")
st.subheader("📈 Metric Comparison Charts")

tab1, tab2, tab3 = st.tabs(["RMSE", "MAE", "R²"])

with tab1:
    fig = px.bar(summary_df, x="Model", y="RMSE", color="Model",
                 title="RMSE by Model (lower is better)", template="plotly_white")
    fig.update_layout(showlegend=False)
    st.plotly_chart(fig, use_container_width=True)

with tab2:
    fig = px.bar(summary_df, x="Model", y="MAE", color="Model",
                 title="MAE by Model (lower is better)", template="plotly_white")
    fig.update_layout(showlegend=False)
    st.plotly_chart(fig, use_container_width=True)

with tab3:
    fig = px.bar(summary_df, x="Model", y="R²", color="Model",
                 title="R² by Model (higher is better)", template="plotly_white")
    fig.update_layout(showlegend=False)
    st.plotly_chart(fig, use_container_width=True)

# ── Overlay predictions ────────────────────────────────────────────────────────
st.markdown("---")
st.subheader("🔮 Overlay: All Model Predictions vs Actual")

test_size = len(y_test)
test_dates = df["Date"].iloc[-test_size:].values

fig_overlay = go.Figure()
fig_overlay.add_trace(go.Scatter(x=test_dates, y=y_test.values,
                                  mode="lines+markers", name="Actual",
                                  line=dict(color="black", width=2)))

colors = px.colors.qualitative.Set2
for i, (name, res) in enumerate(results.items()):
    fig_overlay.add_trace(go.Scatter(x=test_dates, y=res["preds"],
                                     mode="lines", name=name,
                                     line=dict(color=colors[i % len(colors)], dash="dot"),
                                     opacity=0.8))

fig_overlay.update_layout(title=f"All Models — {target} Predictions vs Actual",
                           template="plotly_white", height=480,
                           legend=dict(orientation="h", yanchor="bottom", y=1.02))
st.plotly_chart(fig_overlay, use_container_width=True)

# ── Preferred model selector ───────────────────────────────────────────────────
st.markdown("---")
preferred = st.selectbox("📌 Select preferred model for Prediction page",
                          summary_df["Model"].tolist(),
                          index=0)
st.session_state["preferred_model"] = preferred
st.session_state["preferred_target"] = target
st.info(f"✅ **{preferred}** set as preferred model. Go to the Prediction page to use it.")