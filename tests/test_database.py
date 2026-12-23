import sqlite3
from contextlib import closing

import pytest

from src.db import (add_prediction, get_conn, init_db, list_predictions,
                    set_actual_grade)


@pytest.fixture
def db(tmp_path):
    path = tmp_path / "test.db"
    init_db(path)
    return path


def test_create_and_read_prediction(db):
    pid = add_prediction("Ali", "early", "XGBoost", 11.5, "Likely to Pass", {"age": 16}, db)
    df = list_predictions(db)
    assert len(df) == 1
    assert df.iloc[0]["id"] == pid
    assert df.iloc[0]["student_name"] == "Ali"


def test_same_student_is_reused(db):
    add_prediction("Ali", "early", "XGBoost", 11.5, "Likely to Pass", {}, db)
    add_prediction("Ali", "late", "XGBoost", 8.0, "At Risk", {}, db)
    with closing(get_conn(db)) as conn:
        assert conn.execute("SELECT COUNT(*) FROM students").fetchone()[0] == 1
    assert len(list_predictions(db)) == 2


def test_record_actual_grade(db):
    pid = add_prediction("Sara", "late", "Random Forest", 9.0, "At Risk", {}, db)
    assert set_actual_grade(pid, 12.0, db) is True
    assert list_predictions(db).iloc[0]["actual_grade"] == 12.0
    assert set_actual_grade(9999, 12.0, db) is False


def test_foreign_key_is_enforced(db):
    with closing(get_conn(db)) as conn:
        with pytest.raises(sqlite3.IntegrityError):
            with conn:
                conn.execute(
                    """INSERT INTO predictions
                       (student_id, version, model_name, predicted_grade,
                        risk_status, inputs_json, created_at)
                       VALUES (999, 'early', 'XGBoost', 10, 'Likely to Pass', '{}', 'now')"""
                )


def test_sql_injection_text_is_stored_literally(db):
    evil = "x'); DROP TABLE students; --"
    add_prediction(evil, "early", "XGBoost", 10.0, "Likely to Pass", {}, db)
    assert list_predictions(db).iloc[0]["student_name"] == evil