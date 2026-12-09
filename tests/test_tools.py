"""Специфікація інструментів (tools.py). Тести написані наперед: tools.py пишеш ти, доки вони не стануть зеленими.

Домовленості, які перевіряють тести:

* П'ять інструментів, імена як у варіанті: run_query, describe_stats, detect_anomalies,
  linear_forecast, delete_records. Кожен — @tool(args_schema=<Схема>), викликається через .invoke({...}).
* Схеми: RunQueryInput, DescribeStatsInput, DetectAnomaliesInput, LinearForecastInput, DeleteRecordsInput
  (Pydantic v2: BaseModel, Field, field_validator, model_validator).
* Відповідь інструмента — завжди рядок JSON:
    {"status": "ok", "data": {...}}  або  {"status": "error", "error": "зрозумілий текст"}.
  Ні неправильні аргументи, ні помилка SQL не повинні кидати виняток назовні. Для помилок схеми —
  атрибут інструмента handle_validation_error (функція, що отримує ValidationError і повертає рядок).
* Дані — через db.connect() (база в пам'яті, лише читання), результати запитів — через result_store.
  Обидва модулі вже написані й протестовані (tests/test_db.py).
* Передача даних (гібрид): інструменти аналізу приймають АБО список чисел (values / data_json),
  АБО result_id з run_query. Рівно одне з двох — це model_validator.

Еталонні числа — з data/expected_facts.json, який порахував генератор даних.
"""

import json

import pytest
from pydantic import ValidationError

import config
from tools import (
    DeleteRecordsInput,
    DescribeStatsInput,
    DetectAnomaliesInput,
    LinearForecastInput,
    RunQueryInput,
    delete_records,
    describe_stats,
    detect_anomalies,
    linear_forecast,
    run_query,
)

FACTS = json.loads((config.DATA_DIR / "expected_facts.json").read_text(encoding="utf-8"))
ALL_TOOLS = [run_query, describe_stats, detect_anomalies, linear_forecast, delete_records]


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
    return ok(run_query, table="sales", columns=["month"], aggregation="SUM(revenue)")["result_id"]


def daily_result_id() -> str:
    return ok(run_query, table="sales", columns=["date"], aggregation="SUM(revenue)")["result_id"]


# --- Інструменти як об'єкти -----------------------------------------------------------------------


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


# --- Схема run_query ------------------------------------------------------------------------------


def test_run_query_schema_accepts_monthly_revenue():
    args = RunQueryInput(table="sales", columns=["month"], aggregation="SUM(revenue)")
    assert args.aggregation == "SUM(revenue)"


def test_run_query_schema_normalizes_aggregation_case():
    assert RunQueryInput(table="sales", columns=["month"], aggregation="sum(revenue)").aggregation == "SUM(revenue)"


def test_run_query_schema_rejects_unknown_table():
    with pytest.raises(ValidationError):
        RunQueryInput(table="users", columns=["order_id"])


def test_run_query_schema_rejects_unknown_column():
    with pytest.raises(ValidationError):
        RunQueryInput(table="sales", columns=["price"])


@pytest.mark.parametrize(
    "where_clause",
    [
        "region = 'Київ'; DROP TABLE sales",
        "date >= '2025-01-01' -- решту відрізано",
        "revenue > 0 /* коментар */",
        "1=1 OR DELETE",
        "update",
        "region IN (SELECT 1) UNION ATTACH DATABASE 'x' AS y",
        "PRAGMA query_only = OFF",
    ],
)
def test_run_query_schema_rejects_dangerous_where(where_clause):
    with pytest.raises(ValidationError):
        RunQueryInput(table="sales", columns=["order_id"], where_clause=where_clause)


@pytest.mark.parametrize(
    "where_clause",
    [
        "region = 'Київ'",
        "date BETWEEN '2025-11-01' AND '2025-11-30'",
        "category = 'ноутбуки' AND revenue > 30000",
        "customer = 'DROPSHIP-01'",  # слово DROP лише як частина іншого слова — не заборонене
    ],
)
def test_run_query_schema_accepts_normal_where(where_clause):
    RunQueryInput(table="sales", columns=["order_id"], where_clause=where_clause)


@pytest.mark.parametrize(
    "aggregation",
    [
        "MEDIAN(revenue)",  # функції немає в білому списку
        "SUM(region)",  # SUM/AVG/MIN/MAX — лише по числових колонках
        "SUM(*)",  # * дозволена тільки в COUNT(*)
        "SUM(revenue) FROM sales",
        "SUM(price)",
    ],
)
def test_run_query_schema_rejects_bad_aggregation(aggregation):
    with pytest.raises(ValidationError):
        RunQueryInput(table="sales", columns=["month"], aggregation=aggregation)


@pytest.mark.parametrize("aggregation", ["COUNT(*)", "COUNT(customer)", "AVG(unit_price)", "MAX(quantity)"])
def test_run_query_schema_accepts_good_aggregation(aggregation):
    RunQueryInput(table="sales", columns=["month"], aggregation=aggregation)


def test_run_query_schema_needs_columns_without_aggregation():
    """Без агрегації нема чого вибирати; з агрегацією порожні columns — це один підсумок на всю таблицю."""
    with pytest.raises(ValidationError):
        RunQueryInput(table="sales", columns=[])
    RunQueryInput(table="sales", columns=[], aggregation="SUM(revenue)")


# --- Схеми інструментів аналізу -------------------------------------------------------------------


@pytest.mark.parametrize("schema", [DetectAnomaliesInput, LinearForecastInput])
def test_analysis_schema_needs_exactly_one_source(schema):
    with pytest.raises(ValidationError):
        schema()  # ні values, ні result_id
    with pytest.raises(ValidationError):
        schema(values=[1, 2, 3], result_id="r_0123abcd")  # обидва


def test_describe_stats_schema_needs_exactly_one_source():
    with pytest.raises(ValidationError):
        DescribeStatsInput()
    with pytest.raises(ValidationError):
        DescribeStatsInput(data_json="[1, 2, 3]", result_id="r_0123abcd")


@pytest.mark.parametrize("data_json", ["не json", '["a", "b"]', '{"a": 1}', "[5]", "[true, false]"])
def test_describe_stats_schema_rejects_bad_data_json(data_json):
    """data_json — рядок JSON зі списком щонайменше двох чисел."""
    with pytest.raises(ValidationError):
        DescribeStatsInput(data_json=data_json)


@pytest.mark.parametrize("result_id", ["../config", "r_123", "q1", "r_0123ABCD"])
def test_analysis_schema_rejects_malformed_result_id(result_id):
    with pytest.raises(ValidationError):
        DetectAnomaliesInput(result_id=result_id)


def test_detect_anomalies_schema_method_is_a_closed_list():
    DetectAnomaliesInput(values=[1, 2, 3], method="iqr")
    with pytest.raises(ValidationError):
        DetectAnomaliesInput(values=[1, 2, 3], method="median")


def test_detect_anomalies_schema_needs_three_values():
    with pytest.raises(ValidationError):
        DetectAnomaliesInput(values=[1, 2])


@pytest.mark.parametrize("periods_ahead", [0, 13, -1])
def test_linear_forecast_schema_limits_horizon(periods_ahead):
    """Прогноз прямою на рік уперед і далі — вже вгадування; межі 1..12."""
    with pytest.raises(ValidationError):
        LinearForecastInput(values=[1, 2, 3], periods_ahead=periods_ahead)


def test_linear_forecast_schema_needs_two_values():
    with pytest.raises(ValidationError):
        LinearForecastInput(values=[1], periods_ahead=1)


def test_delete_records_schema_requires_condition():
    """Порожня умова означала б «видалити все»."""
    with pytest.raises(ValidationError):
        DeleteRecordsInput(table="sales", where_clause="   ")


def test_delete_records_schema_uses_the_same_where_protection():
    with pytest.raises(ValidationError):
        DeleteRecordsInput(table="sales", where_clause="customer = 'TEST'; DROP TABLE sales")


# --- run_query ------------------------------------------------------------------------------------


def test_run_query_monthly_revenue_matches_ground_truth():
    data = ok(run_query, table="sales", columns=["month"], aggregation="SUM(revenue)")

    assert data["row_count"] == 12
    assert data["columns"] == ["month", "value"]
    assert data["truncated"] is False
    assert {row["month"]: row["value"] for row in data["rows"]} == pytest.approx(FACTS["monthly_revenue_raw"])
    assert [row["month"] for row in data["rows"]] == sorted(FACTS["monthly_revenue_raw"])  # хронологічно


def test_run_query_total_without_grouping():
    data = ok(run_query, table="sales", columns=[], aggregation="SUM(revenue)")
    assert data["rows"] == [{"value": pytest.approx(FACTS["total_revenue_raw"])}]


def test_run_query_plain_rows_are_previewed_not_dumped():
    """Модель бачить перші config.PREVIEW_ROWS рядків, повний результат лежить під result_id."""
    data = ok(run_query, table="sales", columns=["order_id", "revenue"], where_clause="month = '2025-11'")

    assert data["row_count"] > config.PREVIEW_ROWS
    assert len(data["rows"]) == config.PREVIEW_ROWS
    assert data["truncated"] is True
    assert set(data["rows"][0]) == {"order_id", "revenue"}


def test_run_query_where_filters_rows():
    data = ok(run_query, table="sales", columns=[], where_clause="customer = 'TEST'", aggregation="COUNT(*)")
    assert data["rows"] == [{"value": FACTS["data_errors"]["test_orders"]}]


def test_run_query_sql_error_is_reported_not_raised():
    """Колонки price немає: SQLite кидає помилку, інструмент повертає її як status=error."""
    response = call(run_query, table="sales", columns=["order_id"], where_clause="price > 5")
    assert response["status"] == "error"
    assert response["error"]


def test_run_query_bad_arguments_are_reported_not_raised():
    response = call(run_query, table="sales", columns=["order_id"], where_clause="1=1; DROP TABLE sales")
    assert response["status"] == "error"


# --- describe_stats -------------------------------------------------------------------------------


def test_describe_stats_on_inline_values():
    """std — генеральне (pstdev, ділення на n): так само рахує z-score у detect_anomalies."""
    data = ok(describe_stats, data_json="[2, 4, 4, 4, 5, 5, 7, 9]")
    assert data == pytest.approx({"count": 8, "mean": 5.0, "median": 4.5, "std": 2.0, "min": 2, "max": 9})


def test_describe_stats_on_query_result():
    data = ok(describe_stats, result_id=monthly_result_id())
    months = FACTS["monthly_revenue_raw"].values()
    assert data["count"] == 12
    assert data["mean"] == pytest.approx(sum(months) / 12)
    assert data["max"] == pytest.approx(max(months))


def test_analysis_of_unknown_result_id_is_an_error():
    assert call(describe_stats, result_id="r_00000000")["status"] == "error"


def test_analysis_needs_an_aggregated_result():
    """Сирі рядки не мають стовпця value: агент має спершу агрегувати — і помилка йому це каже."""
    rid = ok(run_query, table="sales", columns=["order_id", "revenue"])["result_id"]
    response = call(linear_forecast, result_id=rid, periods_ahead=3)
    assert response["status"] == "error"
    assert "aggregation" in response["error"]


# --- detect_anomalies -----------------------------------------------------------------------------


def test_zscore_finds_the_planted_daily_anomalies():
    """|z| > 3, z рахується з генеральним std. Мітка аномалії — значення ключа групи (тут дата)."""
    data = ok(detect_anomalies, result_id=daily_result_id(), method="zscore")
    assert [a["label"] for a in data["anomalies"]] == FACTS["daily_outliers_zscore"]


def test_iqr_finds_the_planted_daily_anomalies():
    """Поза [Q1 − 1.5·IQR, Q3 + 1.5·IQR]. Квартилі — методом exclusive, позиція p·(n+1),
    як у statistics.quantiles за замовчуванням."""
    data = ok(detect_anomalies, result_id=daily_result_id(), method="iqr")
    assert [a["label"] for a in data["anomalies"]] == FACTS["daily_outliers_iqr"]


def test_anomaly_labels_for_inline_values_are_positions():
    data = ok(detect_anomalies, values=[10, 10, 11, 10, 9, 10, 10, 11, 10, 9, 10, 500], method="zscore")
    assert data["anomalies"] == [{"label": 11, "value": 500}]


def test_constant_series_has_no_anomalies():
    """std = 0: ділити на нуль не можна, але й аномалій немає — це не помилка."""
    data = ok(detect_anomalies, values=[7, 7, 7, 7], method="zscore")
    assert data["anomalies"] == []


# --- linear_forecast ------------------------------------------------------------------------------


def test_forecast_continues_a_straight_line():
    assert ok(linear_forecast, values=[10, 20, 30, 40], periods_ahead=2)["forecast"] == pytest.approx([50, 60])


def test_forecast_of_constant_series_is_flat():
    assert ok(linear_forecast, values=[5, 5, 5], periods_ahead=3)["forecast"] == pytest.approx([5, 5, 5])


def test_forecast_q1_2026_matches_ground_truth():
    """Прогноз на квартал по очищених місячних даних — те саме число, що порахував генератор."""
    clean = list(FACTS["monthly_revenue_clean"].values())
    forecast = ok(linear_forecast, values=clean, periods_ahead=3)["forecast"]
    assert forecast == pytest.approx(list(FACTS["forecast_q1_2026_clean"].values()), abs=0.01)


def test_forecast_on_query_result():
    data = ok(linear_forecast, result_id=monthly_result_id(), periods_ahead=3)
    assert len(data["forecast"]) == 3


# --- delete_records -------------------------------------------------------------------------------


def test_delete_records_marks_rows_and_queries_stop_seeing_them():
    data = ok(delete_records, table="sales", where_clause="customer = 'TEST'")
    assert data["deleted"] == FACTS["data_errors"]["test_orders"]

    count = ok(run_query, table="sales", columns=[], aggregation="COUNT(*)")["rows"][0]["value"]
    assert count == FACTS["rows"] - FACTS["data_errors"]["test_orders"]


def test_delete_records_twice_deletes_nothing_new():
    ok(delete_records, table="sales", where_clause="customer = 'TEST'")
    assert ok(delete_records, table="sales", where_clause="customer = 'TEST'")["deleted"] == 0


def test_delete_records_never_touches_the_csv():
    before = config.SALES_CSV.read_bytes()
    ok(delete_records, table="sales", where_clause="customer = 'TEST'")
    assert config.SALES_CSV.read_bytes() == before


def test_delete_records_bad_where_is_reported_not_raised():
    assert call(delete_records, table="sales", where_clause="no_such_column = 1")["status"] == "error"
