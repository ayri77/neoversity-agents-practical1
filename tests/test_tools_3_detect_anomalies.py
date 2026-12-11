"""Крок 3 із 5: detect_anomalies — z-score і IQR, порахувані руками."""

import pytest
from pydantic import ValidationError
from tool_helpers import FACTS, daily_result_id, ok

from tools import DetectAnomaliesInput, detect_anomalies


class TestDetectAnomaliesSchema:
    """DetectAnomaliesInput: рівно одне з values / result_id, ≥ 3 значень, method — закритий список."""

    def test_needs_exactly_one_source(self):
        with pytest.raises(ValidationError):
            DetectAnomaliesInput()
        with pytest.raises(ValidationError):
            DetectAnomaliesInput(values=[1, 2, 3], result_id="r_0123abcd")

    def test_needs_three_values(self):
        with pytest.raises(ValidationError):
            DetectAnomaliesInput(values=[1, 2])

    def test_method_is_a_closed_list(self):
        DetectAnomaliesInput(values=[1, 2, 3], method="iqr")
        with pytest.raises(ValidationError):
            DetectAnomaliesInput(values=[1, 2, 3], method="median")

    @pytest.mark.parametrize("result_id", ["../config", "r_123", "q1"])
    def test_rejects_malformed_result_id(self, result_id):
        with pytest.raises(ValidationError):
            DetectAnomaliesInput(result_id=result_id)


class TestDetectAnomaliesTool:
    def test_zscore_finds_the_planted_daily_anomalies(self):
        """|z| > 3, z рахується з генеральним std. Мітка аномалії — значення ключа групи (тут дата)."""
        data = ok(detect_anomalies, result_id=daily_result_id(), method="zscore")
        assert [a["label"] for a in data["anomalies"]] == FACTS["daily_outliers_zscore"]

    def test_iqr_finds_the_planted_daily_anomalies(self):
        """Поза [Q1 − 1.5·IQR, Q3 + 1.5·IQR]. Квартилі — методом exclusive, позиція p·(n+1),
        як у statistics.quantiles за замовчуванням."""
        data = ok(detect_anomalies, result_id=daily_result_id(), method="iqr")
        assert [a["label"] for a in data["anomalies"]] == FACTS["daily_outliers_iqr"]

    def test_labels_for_inline_values_are_positions(self):
        data = ok(detect_anomalies, values=[10, 10, 11, 10, 9, 10, 10, 11, 10, 9, 10, 500], method="zscore")
        assert data["anomalies"] == [{"label": 11, "value": 500}]

    def test_iqr_on_minimum_three_values(self):
        """n = 3: позиція Q3 = 0.75·(3+1) = 3 — рівно останній елемент, сусіда праворуч немає.

        Схема пропускає 3 значення, тож інструмент має порахувати, а не впасти з IndexError.
        """
        data = ok(detect_anomalies, values=[1, 2, 3], method="iqr")
        assert data["anomalies"] == []

    def test_constant_series_has_no_anomalies(self):
        """std = 0: ділити на нуль не можна, але й аномалій немає — це не помилка."""
        data = ok(detect_anomalies, values=[7, 7, 7, 7], method="zscore")
        assert data["anomalies"] == []
