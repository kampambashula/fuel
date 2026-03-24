import streamlit as st
import pandas as pd
import numpy as np
import plotly.graph_objects as go
from utils.data_loader import load_data
from utils.features import engineer_features, time_split
from utils.models import train_all_models, get_feature_importance
from utils.plotting import actual_vs_predicted, feature_importance_bar
from utils.evaluation import evaluate

st.set_page_config(page_title="ML Training", page_icon="🤖", layout="wide")
st.title("🤖 ML Model Training")

df_raw = load_data()
df = engineer_features(df_raw)

# ── Config ─────────────────────────────────────────────────────────────────────
col1, col2 = st.columns([1, 3])
with col1:
    target = st.selectbox("Target Variable", ["Petrol", "Diesel"])
    st.markdown(f"**Train size:** {int(len(df)*0.8)} samples")
    st.markdown(f"**Test size:** {int(len(df)*0.2)} samples")
    run_btn = st.button("▶ Train All Models", type="primary")

with col2:
    st.info("""
    **Models being trained:**
    Linear Regression · Ridge · Lasso · Random Forest · Gradient Boosting · XGBoost* · LightGBM*
    
    *If installed. Uses **chronological 80/20 split** — no shuffling.
    """)

if run_btn or "ml_results" in st.session_state:
    with st.spinner("Training models..."):
        results, trained_models, X_train, X_test, y_train, y_test = train_all_models(df, target)
        st.session_state["ml_results"] = results
        st.session_state["trained_models"] = trained_models
        st.session_state["X_test"] = X_test
        st.session_state["y_test"] = y_test
        st.session_state["ml_target"] = target
        st.session_state["df_feat"] = df

    results = st.session_state["ml_results"]
    trained_models = st.session_state["trained_models"]
    X_test = st.session_state["X_test"]
    y_test = st.session_state["y_test"]
    df_feat = st.session_state["df_feat"]

    # ── Leaderboard ────────────────────────────────────────────────────────────
    st.markdown("---")
    st.subheader("🏆 Model Leaderboard")
    summary_rows = [{
        "Model": name,
        "RMSE": r["RMSE"],
        "MAE": r["MAE"],
        "R²": r["R2"]
    } for name, r in results.items()]
    summary_df = pd.DataFrame(summary_rows).sort_values("RMSE")
    best_model = summary_df.iloc[0]["Model"]
    st.dataframe(
        summary_df.style.highlight_min(subset=["RMSE", "MAE"], color="#c8e6c9")
                        .highlight_max(subset=["R²"], color="#c8e6c9"),
        use_container_width=True
    )
    st.success(f"✅ Best model: **{best_model}** (lowest RMSE)")

    # ── Model deep-dive ────────────────────────────────────────────────────────
    st.markdown("---")
    st.subheader("🔍 Model Deep-Dive")
    selected_model = st.selectbox("Select model to inspect", list(results.keys()),
                                  index=list(results.keys()).index(best_model))

    model_res = results[selected_model]
    c1, c2, c3 = st.columns(3)
    c1.metric("RMSE", f"{model_res['RMSE']:,.0f}")
    c2.metric("MAE", f"{model_res['MAE']:,.0f}")
    c3.metric("R²", f"{model_res['R2']:.4f}")

    test_dates = df_feat["Date"].iloc[-len(y_test):].values

    fig_avp = actual_vs_predicted(test_dates, model_res["y_test"],
                                  model_res["preds"], selected_model, target)
    st.plotly_chart(fig_avp, use_container_width=True)

    # ── Feature importance ─────────────────────────────────────────────────────
    fi = get_feature_importance(trained_models[selected_model], X_test.columns.tolist())
    if fi:
        st.plotly_chart(feature_importance_bar(fi, f"Feature Importance — {selected_model}"),
                        use_container_width=True)
    else:
        st.info("Feature importance not available for this model type.")

    # ── Residuals ──────────────────────────────────────────────────────────────
    st.markdown("---")
    st.subheader("📉 Residual Analysis")
    residuals = model_res["y_test"] - model_res["preds"]

    import plotly.express as px
    c_r1, c_r2 = st.columns(2)
    fig_res = go.Figure(go.Scatter(x=model_res["preds"], y=residuals,
                                   mode="markers", marker=dict(color="steelblue", opacity=0.6)))
    fig_res.add_hline(y=0, line_dash="dot", line_color="red")
    fig_res.update_layout(title="Residuals vs Fitted", xaxis_title="Fitted", yaxis_title="Residual",
                          template="plotly_white", height=350)
    c_r1.plotly_chart(fig_res, use_container_width=True)

    fig_rh = px.histogram(x=residuals, nbins=30, title="Residual Distribution",
                          template="plotly_white", color_discrete_sequence=["orange"])
    c_r2.plotly_chart(fig_rh, use_container_width=True)