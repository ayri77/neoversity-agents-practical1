"""Крок 4 із 5: linear_forecast — пряма методом найменших квадратів, x = 0..n−1."""

import pytest
from pydantic import ValidationError
from tool_helpers import FACTS, call, monthly_result_id, ok

from tools import LinearForecastInput, linear_forecast, run_query


class TestLinearForecastSchema:
    """LinearForecastInput: рівно одне з values / result_id, ≥ 2 значень, горизонт 1..12."""

    def test_needs_exactly_one_source(self):
        with pytest.raises(ValidationError):
            LinearForecastInput()
        with pytest.raises(ValidationError):
            LinearForecastInput(values=[1, 2, 3], result_id="r_0123abcd")

    def test_needs_two_values(self):
        with pytest.raises(ValidationError):
            LinearForecastInput(values=[1], periods_ahead=1)

    @pytest.mark.parametrize("periods_ahead", [0, 13, -1])
    def test_limits_horizon(self, periods_ahead):
        """Прогноз прямою на рік уперед і далі — вже вгадування."""
        with pytest.raises(ValidationError):
            LinearForecastInput(values=[1, 2, 3], periods_ahead=periods_ahead)


class TestLinearForecastTool:
    def test_continues_a_straight_line(self):
        assert ok(linear_forecast, values=[10, 20, 30, 40], periods_ahead=2)["forecast"] == pytest.approx([50, 60])

    def test_constant_series_is_flat(self):
        assert ok(linear_forecast, values=[5, 5, 5], periods_ahead=3)["forecast"] == pytest.approx([5, 5, 5])

    def test_q1_2026_matches_ground_truth(self):
        """Прогноз на квартал по очищених місячних даних — те саме число, що порахував генератор."""
        clean = list(FACTS["monthly_revenue_clean"].values())
        forecast = ok(linear_forecast, values=clean, periods_ahead=3)["forecast"]
        assert forecast == pytest.approx(list(FACTS["forecast_q1_2026_clean"].values()), abs=0.01)

    def test_on_query_result(self):
        data = ok(linear_forecast, result_id=monthly_result_id(), periods_ahead=3)
        assert len(data["forecast"]) == 3

    def test_single_row_result_is_an_error(self):
        """Підсумок без групування — один рядок. Через одну точку пряму не провести (ділення на нуль).

        Схема тут не допоможе: вона бачить лише result_id, а скільки в ньому рядків, видно після завантаження.
        """
        rid = ok(run_query, table="sales", columns=[], aggregation="SUM(revenue)")["result_id"]
        assert call(linear_forecast, result_id=rid, periods_ahead=3)["status"] == "error"

    def test_needs_an_aggregated_result(self):
        """Сирі рядки не мають стовпця value: агент має спершу агрегувати — і помилка йому це каже."""
        rid = ok(run_query, table="sales", columns=["order_id", "revenue"])["result_id"]
        response = call(linear_forecast, result_id=rid, periods_ahead=3)
        assert response["status"] == "error"
        assert "aggregation" in response["error"]
