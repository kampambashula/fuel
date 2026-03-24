import streamlit as st
import pandas as pd
from utils.data_loader import load_data, get_summary
from utils.plotting import correlation_heatmap

st.set_page_config(page_title="Data Overview", page_icon="📊", layout="wide")
st.title("📊 Data Overview")

df = load_data()
summary = get_summary(df)

# ── Dataset info ──────────────────────────────────────────────────────────────
col1, col2, col3, col4 = st.columns(4)
col1.metric("Rows", summary["shape"][0])
col2.metric("Columns", summary["shape"][1])
col3.metric("Date Range", f"{df['Date'].min().strftime('%b %Y')}")
col4.metric("Date Range End", f"{df['Date'].max().strftime('%b %Y')}")

st.markdown("---")

# ── Tabs ──────────────────────────────────────────────────────────────────────
tab1, tab2, tab3, tab4, tab5 = st.tabs(
    ["📄 Head", "📈 Statistics", "❓ Missing Values", "🔤 Data Types", "🔥 Correlation"]
)

with tab1:
    st.subheader("First 10 Rows")
    st.dataframe(df.head(10), use_container_width=True)

with tab2:
    st.subheader("Descriptive Statistics")
    st.dataframe(summary["describe"].T.style.format("{:.2f}"), use_container_width=True)

with tab3:
    st.subheader("Missing Values")
    miss = summary["missing"].reset_index()
    miss.columns = ["Column", "Missing Count"]
    miss["Missing %"] = (miss["Missing Count"] / len(df) * 100).round(2)
    st.dataframe(miss, use_container_width=True)
    if miss["Missing Count"].sum() == 0:
        st.success("✅ No missing values detected.")

with tab4:
    st.subheader("Data Types")
    dtype_df = pd.DataFrame({"Column": df.dtypes.index, "Type": df.dtypes.values})
    st.dataframe(dtype_df, use_container_width=True)

with tab5:
    st.subheader("Correlation Heatmap")
    st.plotly_chart(correlation_heatmap(df), use_container_width=True)
    st.markdown("""
    **Key observations:**
    - `Petrol` and `Diesel` are highly correlated — they follow similar import pricing dynamics.
    - `Dollar` (USD/ZMW) has a strong positive correlation with fuel prices, reflecting Zambia's import dependency.
    - `Crude_oil_Brent` and `Crude_oil_Dubai` are nearly identical — either can serve as a benchmark.
    """)