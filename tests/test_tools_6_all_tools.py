"""Наприкінці: п'ять інструментів разом — імена як у варіанті, описи для моделі."""

import pytest

from tools import delete_records, describe_stats, detect_anomalies, linear_forecast, run_query

ALL_TOOLS = [run_query, describe_stats, detect_anomalies, linear_forecast, delete_records]


def test_tool_names_match_the_variant():
    assert [t.name for t in ALL_TOOLS] == [
        "run_query",
        "describe_stats",
        "detect_anomalies",
        "linear_forecast",
        "delete_records",
    ]


@pytest.mark.parametrize("tool", ALL_TOOLS, ids=lambda t: t.name)
def test_every_tool_has_a_real_description(tool):
    """Опис інструмента — це те, з чого модель вирішує, коли його викликати."""
    assert len(tool.description) > 60
