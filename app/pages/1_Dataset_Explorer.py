import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import pandas as pd
import plotly.express as px
import streamlit as st

from src.common import load_dataset

st.title("Dataset Explorer")
df = load_dataset()

subject = st.selectbox("Subject", ["all", "math", "portuguese"])
view = df if subject == "all" else df[df["subject"] == subject]

c1, c2, c3, c4 = st.columns(4)
c1.metric("Rows", view.shape[0])
c2.metric("Columns", view.shape[1])
c3.metric("Missing values", int(view.isnull().sum().sum()))
c4.metric("Duplicate rows", int(view.duplicated().sum()))

st.subheader("Final grade (G3) distribution")
st.plotly_chart(px.histogram(view, x="G3", nbins=21))

st.subheader("Columns and data types")
info = pd.DataFrame({
    "column": view.columns,
    "dtype": view.dtypes.astype(str).values,
    "missing": view.isnull().sum().values,
})
st.dataframe(info, hide_index=True)

st.subheader("Descriptive statistics (numeric columns)")
st.dataframe(view.describe().T.round(2))

st.subheader("Sample rows")
st.dataframe(view.head(20), hide_index=True)