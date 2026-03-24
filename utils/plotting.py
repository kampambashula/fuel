import plotly.graph_objects as go
import plotly.express as px
import pandas as pd
import numpy as np


def line_chart(df, x, y_cols, title="", height=400):
    fig = go.Figure()
    for col in y_cols:
        fig.add_trace(go.Scatter(x=df[x], y=df[col], mode="lines", name=col))
    fig.update_layout(title=title, height=height, template="plotly_white",
                      legend=dict(orientation="h", yanchor="bottom", y=1.02))
    return fig


def scatter_chart(df, x, y, color=None, title=""):
    fig = px.scatter(df, x=x, y=y, color=color, title=title,
                     trendline="ols", template="plotly_white")
    return fig


def correlation_heatmap(df):
    numeric = df.select_dtypes(include="number")
    corr = numeric.corr()
    fig = go.Figure(data=go.Heatmap(
        z=corr.values,
        x=corr.columns.tolist(),
        y=corr.columns.tolist(),
        colorscale="RdBu_r",
        zmin=-1, zmax=1,
        text=np.round(corr.values, 2),
        texttemplate="%{text}",
    ))
    fig.update_layout(title="Correlation Heatmap", template="plotly_white", height=500)
    return fig


def actual_vs_predicted(dates, y_true, y_pred, model_name, target):
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=dates, y=y_true, mode="lines+markers",
                             name="Actual", line=dict(color="#1f77b4")))
    fig.add_trace(go.Scatter(x=dates, y=y_pred, mode="lines+markers",
                             name="Predicted", line=dict(color="#ff7f0e", dash="dash")))
    fig.update_layout(title=f"{model_name} — Actual vs Predicted ({target})",
                      template="plotly_white", height=400)
    return fig


def feature_importance_bar(importance_dict, title="Feature Importance"):
    items = sorted(importance_dict.items(), key=lambda x: x[1], reverse=True)[:15]
    keys, vals = zip(*items)
    fig = go.Figure(go.Bar(x=list(vals), y=list(keys), orientation="h",
                           marker_color="steelblue"))
    fig.update_layout(title=title, template="plotly_white", height=450,
                      yaxis=dict(autorange="reversed"))
    return fig


def gauge_chart(value, title, max_val=100):
    color = "green" if value < 34 else ("orange" if value < 67 else "red")
    fig = go.Figure(go.Indicator(
        mode="gauge+number",
        value=value,
        title={"text": title},
        gauge={
            "axis": {"range": [0, max_val]},
            "bar": {"color": color},
            "steps": [
                {"range": [0, 33], "color": "#c8e6c9"},
                {"range": [33, 67], "color": "#fff3e0"},
                {"range": [67, 100], "color": "#ffcdd2"},
            ],
        }
    ))
    fig.update_layout(height=250, margin=dict(t=40, b=10))
    return fig


def volatility_chart(df, col="Petrol"):
    rolling_std = df[col].rolling(3).std()
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=df["Date"], y=df[col], name=col,
                             line=dict(color="#1f77b4")))
    fig.add_trace(go.Scatter(
        x=pd.concat([df["Date"], df["Date"][::-1]]),
        y=pd.concat([df[col] + rolling_std, (df[col] - rolling_std)[::-1]]),
        fill="toself", fillcolor="rgba(31,119,180,0.1)",
        line=dict(color="rgba(255,255,255,0)"),
        name="Volatility Band"
    ))

    events = [
        ("2014-07-01", "2016-01-01", "Oil Shock 2014–16", "rgba(255,200,0,0.15)"),
        ("2020-02-01", "2020-09-01", "COVID-19", "rgba(255,0,0,0.15)"),
        ("2022-02-01", "2022-09-01", "Russia-Ukraine", "rgba(128,0,128,0.15)"),
    ]
    for start, end, label, fillc in events:
        fig.add_vrect(x0=start, x1=end, fillcolor=fillc, opacity=0.5,
                      layer="below", line_width=0,
                      annotation_text=label, annotation_position="top left")

    fig.update_layout(title=f"{col} Price with Volatility Bands & Events",
                      template="plotly_white", height=450)
    return fig