import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import pandas as pd
import streamlit as st

from src.common import load_dataset, load_metadata

st.set_page_config(page_title="EduPredict", layout="wide")

st.title("EduPredict")
st.caption("Predicting final student grades: Linear Regression vs Random Forest vs XGBoost")

meta = load_metadata()
results = pd.DataFrame(meta["results"])
df = load_dataset()

c1, c2, c3 = st.columns(3)
c1.metric("Students in dataset", len(df))
c2.metric("Models compared", results["model"].nunique())
c3.metric("Held-out test rows", meta["test_rows"])

st.subheader("Best model per version (test set)")
best = results.loc[results.groupby("version")["R2"].idxmax(), ["version", "model", "MAE", "RMSE", "R2"]]
st.dataframe(best.round(3), hide_index=True)

st.markdown(
    """
**Early** predictions use background facts only (no earlier grades).
**Late** predictions also use the first two period grades (G1, G2).

The "At Risk" flag is a simple rule (predicted grade below 10), not a model.

**Limits:** the data comes from two Portuguese schools, so results may not apply to
other countries without local validation. Predictions are rough estimates meant to
support, not replace, a teacher's judgment.
"""
)