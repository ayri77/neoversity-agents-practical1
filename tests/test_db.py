"""Завантажувач даних і сховище результатів (db.py, result_store.py)."""

import hashlib
import json
import sqlite3

import pytest

import config
import db
import result_store

FACTS = json.loads((config.DATA_DIR / "expected_facts.json").read_text(encoding="utf-8"))


def test_all_csv_rows_are_loaded():
    conn = db.connect()
    assert conn.execute("SELECT COUNT(*) FROM sales").fetchone()[0] == FACTS["rows"]


def test_total_revenue_matches_ground_truth():
    conn = db.connect()
    total = conn.execute("SELECT SUM(revenue) FROM sales").fetchone()[0]
    assert total == pytest.approx(FACTS["total_revenue_raw"])


def test_month_column_is_derived_from_date():
    conn = db.connect()
    rows = conn.execute("SELECT month, SUM(revenue) FROM sales GROUP BY month ORDER BY month").fetchall()
    assert {m: v for m, v in rows} == pytest.approx(FACTS["monthly_revenue_raw"])


def test_numeric_columns_are_numbers_not_text():
    conn = db.connect()
    row = conn.execute("SELECT typeof(row_id), typeof(quantity), typeof(revenue) FROM sales LIMIT 1").fetchone()
    assert tuple(row) == ("integer", "integer", "real")


@pytest.mark.parametrize(
    "statement",
    [
        "DELETE FROM sales",
        "UPDATE sales SET revenue = 0",
        "INSERT INTO sales (order_id) VALUES ('x')",
        "DROP TABLE sales",
    ],
)
def test_connection_is_read_only(statement):
    conn = db.connect()
    with pytest.raises(sqlite3.OperationalError):
        conn.execute(statement)


def test_only_one_statement_per_execute():
    """Ще один бар'єр, який sqlite3 дає безкоштовно: '; DROP ...' не виконається як другий запит."""
    conn = db.connect()
    with pytest.raises(sqlite3.ProgrammingError):
        conn.execute("SELECT 1; SELECT 2")


def test_deleted_rows_disappear_but_csv_is_untouched():
    csv_hash = hashlib.sha256(config.SALES_CSV.read_bytes()).hexdigest()

    marked = db.mark_deleted([1, 2, 3], where_clause="row_id <= 3")

    assert marked == 3
    assert db.connect().execute("SELECT COUNT(*) FROM sales").fetchone()[0] == FACTS["rows"] - 3
    assert hashlib.sha256(config.SALES_CSV.read_bytes()).hexdigest() == csv_hash


def test_marking_twice_counts_only_new_rows():
    db.mark_deleted([1, 2], where_clause="row_id <= 2")
    assert db.mark_deleted([2, 3], where_clause="row_id IN (2, 3)") == 1
    assert db.deleted_row_ids() == {1, 2, 3}


def test_result_roundtrip():
    rid = result_store.save("SELECT 1", ["month", "value"], [{"month": "2025-01", "value": 1.0}], "value")
    assert result_store.RESULT_ID_PATTERN.match(rid)
    assert result_store.load(rid)["rows"] == [{"month": "2025-01", "value": 1.0}]


def test_result_load_rejects_path_like_ids():
    with pytest.raises(ValueError):
        result_store.load("../config")


def test_result_load_unknown_id():
    with pytest.raises(KeyError):
        result_store.load("r_00000000")
