import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from utils.data_loader import load_panel
from utils.macro_data import activity_loadings
from utils.plotting import line_chart, SERIES

st.set_page_config(page_title="Macro Data Panel", page_icon="🗃", layout="wide")
st.title("🗃 Zambia Macro Data Panel")
st.markdown("""
One monthly dataset combining **fuel.csv** (pump prices, oil, FX), **zambia_raw.csv**
(BoZ/ZamStats inflation, copper, maize, interest rates) and **zamstats_clean.csv**
(CPI by division, national average prices, trade). This panel feeds the fuel-shock
transmission, inflation forecast and scenario pages.
""")

p = load_panel()
df = p.reset_index()

c1, c2, c3, c4 = st.columns(4)
c1.metric("Months", f"{len(p)}", f"{p.index[0]:%b %Y} – {p.index[-1]:%b %Y}", delta_color="off")
c2.metric("Series", f"{p.shape[1]}")
c3.metric("Headline inflation", f"{p['Inflation'].dropna().iloc[-1]:.1f}%",
          f"{p['Inflation'].dropna().iloc[-1] - p['Inflation'].dropna().iloc[-13]:+.1f} pp y/y",
          delta_color="inverse")
c4.metric("Diesel (ZMW/L)", f"{p['Diesel'].iloc[-1]:.2f}",
          f"{(p['Diesel'].iloc[-1] / p['Diesel'].iloc[-13] - 1) * 100:+.1f}% y/y", delta_color="inverse")

st.info("**Data fixes applied:** `zambia_raw.csv` dates drift by a day each month from 2019 "
        "(e.g. 2019-02-03) and are normalised to month start. The `Inflation` column in "
        "`fuel.csv` is interpolated; official annual inflation from BoZ/ZamStats replaces it "
        "everywhere in the app. Trade values reported in ZMW are converted to USD at the monthly rate.")

st.markdown("---")
st.subheader("📈 Fuel prices vs inflation components")
tab1, tab2, tab3 = st.tabs(["Annual inflation", "CPI divisions (index)", "Pump prices"])
with tab1:
    st.plotly_chart(line_chart(df, "Date", ["Inflation", "Inflation_Food", "Inflation_NonFood"],
                               "Annual inflation: headline, food, non-food (%)"), use_container_width=True)
with tab2:
    cols = ["CPI_Div_All", "CPI_Transport", "CPI_Food_NAB", "CPI_Housing_Fuels"]
    d = df.dropna(subset=cols).copy()
    for c in cols:
        d[c] = d[c] / d[c].iloc[0] * 100
    st.plotly_chart(line_chart(d, "Date", cols, f"CPI divisions, rebased to 100 = {d['Date'].iloc[0]:%b %Y}"),
                    use_container_width=True)
with tab3:
    st.plotly_chart(line_chart(df, "Date", ["Petrol", "Diesel"], "Pump prices (ZMW per litre)"),
                    use_container_width=True)

st.markdown("---")
st.subheader("🏭 Economic activity proxy")
st.markdown("""
Zambia has no monthly GDP series in this dataset, so activity is measured with a
**composite index**: the first principal component of 12-month growth in
capital + intermediate goods imports (production), consumer goods imports
(household demand), copper prices (mining / export earnings) and the inverted real
lending rate (financing conditions). It is standardised (0 = average, ±1 = one
standard deviation) and is a proxy, not GDP.
""")
c1, c2 = st.columns([2, 1])
with c1:
    fig = go.Figure(go.Scatter(x=p.index, y=p["Activity_Index"], line=dict(color=SERIES[0], width=2),
                               name="Activity index",
                               hovertemplate="%{x|%b %Y}: %{y:.2f} s.d.<extra></extra>"))
    fig.add_hline(y=0, line_width=1, line_color="#9a9993")
    fig.update_layout(template="plotly_white", height=360, title="Activity index (s.d.)",
                      margin=dict(t=50, b=30))
    st.plotly_chart(fig, use_container_width=True)
with c2:
    st.markdown("**Correlation of components with the index**")
    st.dataframe(activity_loadings(p).rename("Correlation").to_frame(), use_container_width=True)

st.markdown("---")
st.subheader("🧩 Coverage by series")
cov = pd.DataFrame({
    "Observations": p.notna().sum(),
    "First": p.apply(lambda s: s.first_valid_index()).dt.strftime("%b %Y"),
    "Last": p.apply(lambda s: s.last_valid_index()).dt.strftime("%b %Y"),
})
st.dataframe(cov, use_container_width=True, height=420)

with st.expander("Raw panel"):
    st.dataframe(p.round(3), use_container_width=True)
    st.download_button("Download panel (CSV)", p.to_csv().encode(), "zambia_macro_panel.csv", "text/csv")
