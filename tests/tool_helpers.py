"""Спільне для тестів інструментів: виклик як у агента, розбір JSON, еталонні числа.

Тести інструментів розкладені по файлах test_tools_1_* … test_tools_6_* у порядку роботи:
кожен файл імпортує лише свій інструмент, тож поки наступного ще немає, попередні вже запускаються.
"""

import json

import config

FACTS = json.loads((config.DATA_DIR / "expected_facts.json").read_text(encoding="utf-8"))


def call(tool, **kwargs) -> dict:
    """Викликає інструмент так, як це зробить агент, і розбирає JSON-відповідь."""
    raw = tool.invoke(kwargs)
    assert isinstance(raw, str), "інструмент повертає рядок JSON, а не dict"
    return json.loads(raw)


def ok(tool, **kwargs) -> dict:
    """Виклик, який має бути успішним; повертає data."""
    response = call(tool, **kwargs)
    assert response["status"] == "ok", response
    return response["data"]


def monthly_result_id() -> str:
    """result_id місячної виручки. Імпорт усередині: файл run_query не залежить від цього модуля."""
    from tools import run_query

    return ok(run_query, table="sales", columns=["month"], aggregation="SUM(revenue)")["result_id"]


def daily_result_id() -> str:
    from tools import run_query

    return ok(run_query, table="sales", columns=["date"], aggregation="SUM(revenue)")["result_id"]
