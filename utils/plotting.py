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


# ── Fuel-shock model charts ─────────────────────────────────────────────────
# Fixed categorical order (validated reference palette); never cycled.
SERIES = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4", "#008300", "#4a3aa7", "#e34948"]


def _rgba(hex_color, alpha):
    h = hex_color.lstrip("#")
    r, g, b = (int(h[i:i + 2], 16) for i in (0, 2, 4))
    return f"rgba({r},{g},{b},{alpha})"


def _band(fig, x, lo, hi, color, name, alpha=0.15, showlegend=True):
    x = list(x)
    fig.add_trace(go.Scatter(
        x=x + x[::-1], y=list(hi) + list(lo)[::-1], fill="toself",
        fillcolor=_rgba(color, alpha), line=dict(width=0), hoverinfo="skip",
        name=name, showlegend=showlegend))


def _finish(fig, title, ytitle, xtitle="", height=380):
    fig.update_layout(title=title, template="plotly_white", height=height,
                      hovermode="x unified", yaxis_title=ytitle, xaxis_title=xtitle,
                      legend=dict(orientation="h", yanchor="bottom", y=1.02),
                      margin=dict(t=70, b=40))
    fig.add_hline(y=0, line_width=1, line_color="#9a9993")
    return fig


def irf_chart(lp, title, ytitle="% per 1% fuel increase", color=SERIES[0], h_max=None):
    """Cumulative response with 68% / 90% bands from a local-projection frame."""
    d = lp if h_max is None else lp[lp["h"] <= h_max]
    fig = go.Figure()
    _band(fig, d["h"], d["lo90"], d["hi90"], color, "90% band", 0.12)
    _band(fig, d["h"], d["lo68"], d["hi68"], color, "68% band", 0.22)
    fig.add_trace(go.Scatter(x=d["h"], y=d["beta"], mode="lines+markers", name="Estimate",
                             line=dict(color=color, width=2), marker=dict(size=8),
                             hovertemplate="Month %{x}: %{y:.3f}<extra></extra>"))
    return _finish(fig, title, ytitle, "Months after fuel price change")


def multi_irf_chart(curves: dict, title, ytitle="% per 1% fuel increase"):
    """Several point-estimate responses on one axis (legend + colors in fixed order)."""
    fig = go.Figure()
    for i, (name, d) in enumerate(curves.items()):
        fig.add_trace(go.Scatter(x=d["h"], y=d["beta"], mode="lines+markers", name=name,
                                 line=dict(color=SERIES[i % len(SERIES)], width=2),
                                 marker=dict(size=8),
                                 hovertemplate=name + ", month %{x}: %{y:.3f}<extra></extra>"))
    return _finish(fig, title, ytitle, "Months after fuel price change")


def fan_chart(history: pd.Series, fc: pd.DataFrame, title, ytitle="Annual inflation (%)"):
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=history.index, y=history, name="Actual",
                             line=dict(color=SERIES[0], width=2),
                             hovertemplate="%{x|%b %Y}: %{y:.1f}%<extra></extra>"))
    if "yoy_p05" in fc:
        _band(fig, fc.index, fc["yoy_p05"], fc["yoy_p95"], SERIES[1], "90% interval", 0.12)
        _band(fig, fc.index, fc["yoy_p10"], fc["yoy_p90"], SERIES[1], "80% interval", 0.22)
    fig.add_trace(go.Scatter(x=fc.index, y=fc["yoy"], name="Forecast",
                             line=dict(color=SERIES[1], width=2, dash="dash"),
                             hovertemplate="%{x|%b %Y}: %{y:.1f}%<extra></extra>"))
    fig.add_hrect(y0=6, y1=8, fillcolor="rgba(0,131,0,0.07)", line_width=0,
                  annotation_text="BoZ target band 6–8%", annotation_position="top left")
    return _finish(fig, title, ytitle, height=420)


def scenario_vs_baseline_chart(df: pd.DataFrame, title):
    fig = go.Figure()
    _band(fig, df.index, df["scenario_lo"], df["scenario_hi"], SERIES[1], "Scenario 90% band", 0.15)
    fig.add_trace(go.Scatter(x=df.index, y=df["baseline"], name="Baseline (no hike)",
                             line=dict(color=SERIES[0], width=2),
                             hovertemplate="%{x|%b %Y}: %{y:.2f}%<extra></extra>"))
    fig.add_trace(go.Scatter(x=df.index, y=df["scenario"], name="With fuel hike",
                             line=dict(color=SERIES[1], width=2),
                             hovertemplate="%{x|%b %Y}: %{y:.2f}%<extra></extra>"))
    return _finish(fig, title, "Annual inflation (%)", height=400)


def path_chart(d: pd.DataFrame, title, ytitle, value_col="level", color=SERIES[0]):
    fig = go.Figure()
    if value_col == "level":
        _band(fig, d["date"], d["lo"], d["hi"], color, "90% band", 0.15)
    fig.add_trace(go.Scatter(x=d["date"], y=d[value_col], mode="lines+markers", name="Effect",
                             line=dict(color=color, width=2), marker=dict(size=8),
                             hovertemplate="%{x|%b %Y}: %{y:.2f}<extra></extra>"))
    return _finish(fig, title, ytitle, height=320)


def stacked_share_chart(df: pd.DataFrame, title, xtitle="Months ahead"):
    """Stacked shares (e.g. variance decomposition); columns in fixed color order."""
    fig = go.Figure()
    for i, c in enumerate(df.columns):
        fig.add_trace(go.Bar(x=df.index, y=df[c] * 100, name=c,
                             marker=dict(color=SERIES[i % len(SERIES)],
                                         line=dict(color="#fcfcfb", width=1)),
                             hovertemplate=c + ": %{y:.1f}%<extra></extra>"))
    fig.update_layout(barmode="stack")
    return _finish(fig, title, "Share of forecast-error variance (%)", xtitle, height=420)
