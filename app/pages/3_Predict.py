import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import streamlit as st

from src.common import (MODEL_NAMES, VERSIONS, feature_columns, load_metadata,
                        predict_grade, risk_status)
from src.db import add_prediction

st.title("Predict Final Grade")
opts = load_metadata()["feature_options"]

LABELS = {"early": "Early (background only)", "late": "Late (uses G1 and G2)"}
c1, c2 = st.columns(2)
version = c1.radio("Prediction type", VERSIONS, format_func=LABELS.get, horizontal=True)
model_name = c2.selectbox("Model", MODEL_NAMES, index=2)

with st.form("predict_form"):
    student_name = st.text_input("Student name or ID", max_chars=100)
    values = {}
    grid = st.columns(3)
    for i, col in enumerate(feature_columns(version)):
        o, box, key = opts[col], grid[i % 3], f"{version}_{col}"
        if o["type"] == "category":
            values[col] = box.selectbox(col, o["values"], key=key)
        else:
            lo, hi, med = o["min"], o["max"], o["median"]
            if col in ("G1", "G2"):
                lo, hi = 0.0, 20.0
            if float(lo).is_integer() and float(hi).is_integer():
                values[col] = box.number_input(col, min_value=int(lo), max_value=int(hi),
                                               value=int(round(med)), step=1, key=key)
            else:
                values[col] = box.number_input(col, min_value=float(lo), max_value=float(hi),
                                               value=float(med), key=key)
    submitted = st.form_submit_button("Predict")

if submitted:
    name = student_name.strip()
    if not name:
        st.error("Please enter a student name or ID.")
    else:
        grade = predict_grade(version, model_name, values)
        risk = risk_status(grade)
        add_prediction(name, version, model_name, grade, risk, values)

        st.metric("Predicted final grade", f"{grade} / 20")
        if risk == "At Risk":
            st.error("At Risk (predicted grade below 10)")
        else:
            st.success("Likely to Pass (predicted grade 10 or above)")
        st.caption("The risk flag is a simple rule, not a model. Predictions are estimates "
                   "and should support a teacher's judgment, not replace it. Saved to History.")