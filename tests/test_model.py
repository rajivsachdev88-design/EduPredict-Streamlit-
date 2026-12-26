import pytest

from src.common import (MODEL_NAMES, VERSIONS, feature_columns, load_model,
                        predict_grade, risk_status)


@pytest.mark.parametrize("version", VERSIONS)
@pytest.mark.parametrize("model_name", MODEL_NAMES)
def test_every_model_loads(version, model_name):
    assert hasattr(load_model(version, model_name), "predict")


@pytest.mark.parametrize("version", VERSIONS)
@pytest.mark.parametrize("model_name", MODEL_NAMES)
def test_prediction_is_number_in_range(version, model_name, early_features, late_features):
    feats = early_features if version == "early" else late_features
    grade = predict_grade(version, model_name, feats)
    assert isinstance(grade, float)
    assert 0 <= grade <= 20


def test_early_version_excludes_earlier_grades():
    assert "G1" not in feature_columns("early")
    assert "G2" not in feature_columns("early")
    assert "G1" in feature_columns("late")


def test_missing_feature_is_rejected(early_features):
    early_features.pop("age")
    with pytest.raises(ValueError):
        predict_grade("early", "Linear Regression", early_features)


def test_risk_rule_threshold():
    assert risk_status(9.99) == "At Risk"
    assert risk_status(0) == "At Risk"
    assert risk_status(10) == "Likely to Pass"
    assert risk_status(20) == "Likely to Pass"
