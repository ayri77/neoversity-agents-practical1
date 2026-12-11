"""Крок 2 із 5: describe_stats і спільний помічник «числа з values або з result_id».

Помічник знадобиться ще detect_anomalies і linear_forecast, тому він пишеться тут один раз.
Тести з result_id спираються на run_query з кроку 1.
"""

import pytest
from pydantic import ValidationError
from tool_helpers import FACTS, call, monthly_result_id, ok

from tools import DescribeStatsInput, describe_stats, run_query


class TestDescribeStatsSchema:
    """DescribeStatsInput: рівно одне з data_json / result_id; data_json — JSON-список ≥ 2 чисел."""

    def test_needs_exactly_one_source(self):
        with pytest.raises(ValidationError):
            DescribeStatsInput()  # ні data_json, ні result_id
        with pytest.raises(ValidationError):
            DescribeStatsInput(data_json="[1, 2, 3]", result_id="r_0123abcd")  # обидва

    @pytest.mark.parametrize("data_json", ["не json", '["a", "b"]', '{"a": 1}', "[5]", "[true, false]"])
    def test_rejects_bad_data_json(self, data_json):
        with pytest.raises(ValidationError):
            DescribeStatsInput(data_json=data_json)

    @pytest.mark.parametrize("result_id", ["../config", "r_123", "q1", "r_0123ABCD"])
    def test_rejects_malformed_result_id(self, result_id):
        """Формат r_ + 8 малих hex-символів, як у result_store.RESULT_ID_PATTERN."""
        with pytest.raises(ValidationError):
            DescribeStatsInput(result_id=result_id)


class TestDescribeStatsTool:
    def test_on_inline_values(self):
        """std — генеральне (pstdev, ділення на n): так само рахує z-score у detect_anomalies."""
        data = ok(describe_stats, data_json="[2, 4, 4, 4, 5, 5, 7, 9]")
        assert data == pytest.approx({"count": 8, "mean": 5.0, "median": 4.5, "std": 2.0, "min": 2, "max": 9})

    def test_on_query_result(self):
        data = ok(describe_stats, result_id=monthly_result_id())
        months = FACTS["monthly_revenue_raw"].values()
        assert data["count"] == 12
        assert data["mean"] == pytest.approx(sum(months) / 12)
        assert data["max"] == pytest.approx(max(months))

    def test_unknown_result_id_is_an_error(self):
        assert call(describe_stats, result_id="r_00000000")["status"] == "error"

    def test_non_numeric_result_is_an_error(self):
        """Після MAX(date) у value лежать дати-рядки: рахувати по них статистику не можна."""
        rid = ok(run_query, table="sales", columns=["month"], aggregation="MAX(date)")["result_id"]
        response = call(describe_stats, result_id=rid)
        assert response["status"] == "error"
