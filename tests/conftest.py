import pytest

from src.common import feature_columns, load_metadata


def _valid_features(version):
    opts = load_metadata()["feature_options"]
    values = {}
    for col in feature_columns(version):
        o = opts[col]
        if o["type"] == "category":
            values[col] = o["values"][0]
        else:
            values[col] = o["median"]
    return values


@pytest.fixture
def early_features():
    return _valid_features("early")


@pytest.fixture
def late_features():
    return _valid_features("late")