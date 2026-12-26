import json
from functools import lru_cache
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
MODELS_DIR = ROOT / "models"
DATA_PATH = ROOT / "data" / "processed" / "students_combined.csv"

RISK_THRESHOLD = 10
MODEL_NAMES = ["Linear Regression", "Random Forest", "XGBoost"]
VERSIONS = ["early", "late"]


def risk_status(grade: float) -> str:
    """Rule-based indicator on the predicted grade. NOT a machine learning model."""
    return "At Risk" if grade < RISK_THRESHOLD else "Likely to Pass"


@lru_cache(maxsize=1)
def load_metadata() -> dict:
    with open(MODELS_DIR / "metadata.json") as f:
        return json.load(f)


@lru_cache(maxsize=None)
def load_model(version: str, model_name: str):
    stem = f"{version}__{model_name.replace(' ', '_')}"
    if model_name == "XGBoost":
        from sklearn.pipeline import Pipeline
        from xgboost import XGBRegressor

        preprocess = joblib.load(MODELS_DIR / f"{stem}_preprocess.joblib")
        booster = XGBRegressor()
        booster.load_model(MODELS_DIR / f"{stem}.json")
        return Pipeline([("preprocess", preprocess), ("model", booster)])
    return joblib.load(MODELS_DIR / f"{stem}.joblib")

@lru_cache(maxsize=1)
def load_dataset() -> pd.DataFrame:
    return pd.read_csv(DATA_PATH)


def feature_columns(version: str) -> list:
    meta = load_metadata()
    dropped = set(meta["drop_columns"][version])
    return [c for c in meta["feature_options"] if c not in dropped]


def predict_grade(version: str, model_name: str, features: dict) -> float:
    cols = feature_columns(version)
    missing = [c for c in cols if c not in features]
    if missing:
        raise ValueError(f"Missing features: {missing}")
    X = pd.DataFrame([{c: features[c] for c in cols}])
    raw = float(load_model(version, model_name).predict(X)[0])
    return round(float(np.clip(raw, 0, 20)), 2)  # policy: grades live in 0-20