import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import streamlit as st

from src.common import MODEL_NAMES
from src.db import list_predictions, set_actual_grade

st.title("Prediction History")

with st.expander("Record an actual grade for a prediction"):
    with st.form("actual_form"):
        pid = st.number_input("Prediction ID", min_value=1, step=1)
        actual = st.number_input("Actual final grade (0-20)", min_value=0.0, max_value=20.0, step=1.0)
        if st.form_submit_button("Save"):
            if set_actual_grade(int(pid), float(actual)):
                st.success("Saved.")
            else:
                st.error("No prediction with that ID.")

hist = list_predictions()
if hist.empty:
    st.info("No predictions yet. Make one on the Predict page.")
    st.stop()

c1, c2, c3 = st.columns(3)
search = c1.text_input("Search by student")
risk = c2.selectbox("Risk", ["All", "At Risk", "Likely to Pass"])
model = c3.selectbox("Model", ["All"] + MODEL_NAMES)

view = hist
if search:
    view = view[view["student_name"].str.contains(search, case=False, na=False, regex=False)]
if risk != "All":
    view = view[view["risk_status"] == risk]
if model != "All":
    view = view[view["model_name"] == model]

view = view.assign(error=(view["actual_grade"] - view["predicted_grade"]).round(2))

m1, m2, m3 = st.columns(3)
m1.metric("Predictions shown", len(view))
m2.metric("At risk", int((view["risk_status"] == "At Risk").sum()))
done = view.dropna(subset=["actual_grade"])
m3.metric("Mean abs. error (with actual grade)",
          f"{done['error'].abs().mean():.2f}" if not done.empty else "n/a")

st.dataframe(view, hide_index=True)