import streamlit as st
import pandas as pd

st.set_page_config(
    page_title="AI Multimedia Analytics",
    layout="wide"
)

st.title("🎥 AI Multimedia Analytics Dashboard")

# Read CSV
try:
    df = pd.read_csv("Datasets/analytics.csv")
except:
    st.error("analytics.csv not found")
    st.stop()

if len(df) == 0:
    st.warning("No data available")
    st.stop()

# ======================
# KPI CARDS
# ======================

col1, col2, col3 = st.columns(3)

with col1:
    st.metric(
        label="👥 Total Persons",
        value=int(df["Persons"].sum())
    )

with col2:
    st.metric(
        label="📱 Total Phones",
        value=int(df["Phones"].sum())
    )

with col3:
    st.metric(
        label="📊 Records Logged",
        value=len(df)
    )

st.divider()

# ======================
# LATEST DETECTION
# ======================

st.subheader("🕒 Latest Detection")

latest = df.iloc[-1]

col1, col2, col3 = st.columns(3)

with col1:
    st.info(f"Timestamp\n\n{latest['Timestamp']}")

with col2:
    st.success(f"Persons\n\n{latest['Persons']}")

with col3:
    st.warning(f"Phones\n\n{latest['Phones']}")

st.divider()

# ======================
# CHARTS
# ======================

st.subheader("📈 Persons Trend")
st.line_chart(df["Persons"])

st.subheader("📈 Phones Trend")
st.line_chart(df["Phones"])

st.divider()

# ======================
# SUMMARY
# ======================

st.subheader("📋 Summary")

summary = pd.DataFrame({
    "Metric": [
        "Maximum Persons",
        "Maximum Phones",
        "Average Persons",
        "Average Phones"
    ],
    "Value": [
        df["Persons"].max(),
        df["Phones"].max(),
        round(df["Persons"].mean(), 2),
        round(df["Phones"].mean(), 2)
    ]
})

st.table(summary)

st.divider()

# ======================
# DATASET
# ======================

st.subheader("🗂 Dataset")

st.dataframe(
    df,
    use_container_width=True
)