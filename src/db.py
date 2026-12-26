import json
import os
import sqlite3
from contextlib import closing
from datetime import datetime
from pathlib import Path

import pandas as pd

DEFAULT_DB = Path(__file__).resolve().parent.parent / "database" / "edupredict.db"


def _path(db_path=None) -> Path:
    return Path(db_path or os.environ.get("DB_PATH", DEFAULT_DB))


def get_conn(db_path=None):
    path = _path(db_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(path)
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA foreign_keys = ON")
    return conn


def init_db(db_path=None):
    with closing(get_conn(db_path)) as conn, conn:
        conn.executescript(
            """
            CREATE TABLE IF NOT EXISTS students (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                student_name TEXT NOT NULL UNIQUE,
                created_at TEXT NOT NULL
            );
            CREATE TABLE IF NOT EXISTS predictions (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                student_id INTEGER NOT NULL REFERENCES students(id),
                version TEXT NOT NULL,
                model_name TEXT NOT NULL,
                predicted_grade REAL NOT NULL,
                risk_status TEXT NOT NULL,
                inputs_json TEXT NOT NULL,
                actual_grade REAL,
                created_at TEXT NOT NULL
            );
            """
        )


def _now() -> str:
    return datetime.now().isoformat(timespec="seconds")


def add_prediction(student_name, version, model_name, predicted_grade,
                   risk, inputs, db_path=None) -> int:
    init_db(db_path)
    with closing(get_conn(db_path)) as conn, conn:
        conn.execute(
            "INSERT OR IGNORE INTO students (student_name, created_at) VALUES (?, ?)",
            (student_name, _now()),
        )
        sid = conn.execute(
            "SELECT id FROM students WHERE student_name = ?", (student_name,)
        ).fetchone()["id"]
        cur = conn.execute(
            """INSERT INTO predictions
               (student_id, version, model_name, predicted_grade, risk_status,
                inputs_json, created_at)
               VALUES (?, ?, ?, ?, ?, ?, ?)""",
            (sid, version, model_name, predicted_grade, risk,
             json.dumps(inputs, default=str), _now()),
        )
        return cur.lastrowid


def list_predictions(db_path=None) -> pd.DataFrame:
    init_db(db_path)
    with closing(get_conn(db_path)) as conn:
        return pd.read_sql_query(
            """SELECT p.id, s.student_name, p.version, p.model_name,
                      p.predicted_grade, p.risk_status, p.actual_grade, p.created_at
               FROM predictions p JOIN students s ON s.id = p.student_id
               ORDER BY p.id DESC""",
            conn,
        )


def set_actual_grade(prediction_id: int, actual_grade: float, db_path=None) -> bool:
    init_db(db_path)
    with closing(get_conn(db_path)) as conn, conn:
        cur = conn.execute(
            "UPDATE predictions SET actual_grade = ? WHERE id = ?",
            (actual_grade, prediction_id),
        )
        return cur.rowcount == 1