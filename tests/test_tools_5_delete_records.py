"""Крок 5 із 5: delete_records — позначає рядки в оверлеї, CSV не змінює.

Підтвердження людини (HITL) тут не перевіряється: воно буде в графі, не в інструменті.
"""

import pytest
from pydantic import ValidationError
from tool_helpers import FACTS, call, ok

import config
from tools import DeleteRecordsInput, delete_records, run_query


class TestDeleteRecordsSchema:
    def test_requires_condition(self):
        """Порожня умова означала б «видалити все»."""
        with pytest.raises(ValidationError):
            DeleteRecordsInput(table="sales", where_clause="   ")

    def test_uses_the_same_where_protection(self):
        with pytest.raises(ValidationError):
            DeleteRecordsInput(table="sales", where_clause="customer = 'TEST'; DROP TABLE sales")


class TestDeleteRecordsTool:
    def test_marks_rows_and_queries_stop_seeing_them(self):
        data = ok(delete_records, table="sales", where_clause="customer = 'TEST'")
        assert data["deleted"] == FACTS["data_errors"]["test_orders"]

        count = ok(run_query, table="sales", columns=[], aggregation="COUNT(*)")["rows"][0]["value"]
        assert count == FACTS["rows"] - FACTS["data_errors"]["test_orders"]

    def test_twice_deletes_nothing_new(self):
        ok(delete_records, table="sales", where_clause="customer = 'TEST'")
        assert ok(delete_records, table="sales", where_clause="customer = 'TEST'")["deleted"] == 0

    def test_never_touches_the_csv(self):
        before = config.SALES_CSV.read_bytes()
        ok(delete_records, table="sales", where_clause="customer = 'TEST'")
        assert config.SALES_CSV.read_bytes() == before

    def test_bad_where_is_reported_not_raised(self):
        assert call(delete_records, table="sales", where_clause="no_such_column = 1")["status"] == "error"
