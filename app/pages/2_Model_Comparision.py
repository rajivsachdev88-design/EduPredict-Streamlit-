import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import numpy as np
import pandas as pd
import plotly.express as px
import streamlit as st

from src.common import MODEL_NAMES, VERSIONS, load_metadata

st.title("Model Comparison")
meta = load_metadata()
results = pd.DataFrame(meta["results"])

st.subheader("Test-set metrics")
st.dataframe(results.round(3), hide_index=True)
st.caption("CV_R2 columns come from 5-fold cross-validation on the training set only.")

metric = st.radio("Chart metric", ["R2", "RMSE", "MAE"], horizontal=True)
st.plotly_chart(px.bar(results, x="model", y=metric, color="version", barmode="group"))

st.subheader("Actual vs predicted")
c1, c2 = st.columns(2)
version = c1.selectbox("Version", VERSIONS)
model = c2.selectbox("Model", MODEL_NAMES)
key = f"{version}__{model}"

y = np.array(meta["y_test"])
p = np.array(meta["predictions"][key])

fig = px.scatter(x=y, y=p, opacity=0.6, labels={"x": "Actual G3", "y": "Predicted G3"})
fig.add_shape(type="line", x0=0, y0=0, x1=20, y1=20, line=dict(dash="dash"))
st.plotly_chart(fig)

st.subheader("Residuals (actual minus predicted)")
st.plotly_chart(px.histogram(x=y - p, nbins=25, labels={"x": "Residual"}))

st.subheader("Feature influence (top 15)")
imp = pd.DataFrame(meta["importances"][key])
imp["abs"] = imp["value"].abs()
top = imp.nlargest(15, "abs").sort_values("abs")
st.plotly_chart(px.bar(top, x="value", y="feature", orientation="h"))
if model == "Linear Regression":
    st.caption("Coefficients: positive values raise the predicted grade, negative values lower it.")
else:
    st.caption("Importances show how much a feature is used, not the direction of its effect.")