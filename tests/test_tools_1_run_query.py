"""Крок 1 із 5: run_query — схема RunQueryInput (три шари захисту) і сам запит.

Домовленості для всіх інструментів:

* Інструмент — @tool(args_schema=<Схема>), викликається через .invoke({...}).
* Відповідь — завжди рядок JSON: {"status": "ok", "data": {...}} або {"status": "error", "error": "..."}.
  Ні неправильні аргументи, ні помилка SQL не кидають виняток назовні. Для помилок схеми —
  атрибут інструмента handle_validation_error (функція: ValidationError → рядок).
* Дані — через db.connect() (база в пам'яті, лише читання), результати — через result_store.

Еталонні числа — з data/expected_facts.json, який порахував генератор даних.
"""

import pytest
from pydantic import ValidationError
from tool_helpers import FACTS, call, ok

import config
import result_store
from tools import RunQueryInput, run_query


class TestRunQuerySchema:
    """RunQueryInput: білий список для table/columns/aggregation, чорний список для where_clause."""

    def test_accepts_monthly_revenue(self):
        args = RunQueryInput(table="sales", columns=["month"], aggregation="SUM(revenue)")
        assert args.aggregation == "SUM(revenue)"

    def test_normalizes_aggregation_case(self):
        assert RunQueryInput(table="sales", columns=["month"], aggregation="sum(revenue)").aggregation == "SUM(revenue)"

    def test_rejects_unknown_table(self):
        with pytest.raises(ValidationError):
            RunQueryInput(table="users", columns=["order_id"])

    def test_rejects_unknown_column(self):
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
    def test_rejects_dangerous_where(self, where_clause):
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
    def test_accepts_normal_where(self, where_clause):
        RunQueryInput(table="sales", columns=["order_id"], where_clause=where_clause)

    @pytest.mark.parametrize(
        "aggregation",
        [
            "MEDIAN(revenue)",  # функції немає в білому списку
            "SUM(region)",  # SUM/AVG — лише по числових колонках
            "AVG(date)",
            "MIN(region)",  # MIN/MAX — по числах і датах, але не по будь-якому тексту
            "MAX(customer)",
            "SUM(*)",  # * дозволена тільки в COUNT(*)
            "SUM(revenue) FROM sales",
            "SUM(price)",
        ],
    )
    def test_rejects_bad_aggregation(self, aggregation):
        with pytest.raises(ValidationError):
            RunQueryInput(table="sales", columns=["month"], aggregation=aggregation)

    @pytest.mark.parametrize("aggregation", ["COUNT(*)", "COUNT(customer)", "AVG(unit_price)", "MAX(quantity)"])
    def test_accepts_good_aggregation(self, aggregation):
        RunQueryInput(table="sales", columns=["month"], aggregation=aggregation)

    @pytest.mark.parametrize("aggregation", ["MIN(date)", "MAX(date)", "MIN(month)", "MAX(month)"])
    def test_min_max_work_on_dates(self, aggregation):
        """Дати — текст у форматі ISO (2025-03-21), він упорядковується так само, як дати.

        Так агент може сам дізнатися період даних, не вгадуючи його. Колонки-дати — config.DATE_COLUMNS.
        """
        RunQueryInput(table="sales", columns=[], aggregation=aggregation)

    def test_accepts_explicit_none(self):
        """Модель часто надсилає null замість того, щоб пропустити поле: тоді валідатор отримує None."""
        args = RunQueryInput(table="sales", columns=["month"], aggregation=None, where_clause=None)
        assert args.aggregation is None
        assert args.where_clause is None

    def test_needs_columns_without_aggregation(self):
        """Без агрегації нема чого вибирати; з агрегацією порожні columns — один підсумок на всю таблицю."""
        with pytest.raises(ValidationError):
            RunQueryInput(table="sales", columns=[])
        RunQueryInput(table="sales", columns=[], aggregation="SUM(revenue)")


class TestRunQueryTool:
    """run_query: SQL з GROUP BY/ORDER BY, прев'ю замість усіх рядків, помилки — конвертом."""

    def test_monthly_revenue_matches_ground_truth(self):
        data = ok(run_query, table="sales", columns=["month"], aggregation="SUM(revenue)")

        assert data["row_count"] == 12
        assert data["columns"] == ["month", "value"]
        assert data["truncated"] is False
        assert {row["month"]: row["value"] for row in data["rows"]} == pytest.approx(FACTS["monthly_revenue_raw"])
        assert [row["month"] for row in data["rows"]] == sorted(FACTS["monthly_revenue_raw"])  # хронологічно

    def test_total_without_grouping(self):
        data = ok(run_query, table="sales", columns=[], aggregation="SUM(revenue)")
        assert data["rows"] == [{"value": pytest.approx(FACTS["total_revenue_raw"])}]

    def test_grouping_by_two_columns(self):
        """columns=["month", "region"] → GROUP BY і ORDER BY обома: 12 місяців × 5 регіонів.

        Агрегат — як і завжди, один стовпець value. 60 рядків більше за прев'ю,
        тож повний результат перевіряється через result_store.
        """
        data = ok(run_query, table="sales", columns=["month", "region"], aggregation="SUM(revenue)")

        assert data["row_count"] == 60
        assert data["columns"] == ["month", "region", "value"]
        assert data["truncated"] is True
        keys = [(row["month"], row["region"]) for row in data["rows"]]
        assert keys == sorted(keys)  # спершу за місяцем, усередині місяця — за регіоном

        rows = result_store.load(data["result_id"])["rows"]
        january = sum(row["value"] for row in rows if row["month"] == "2025-01")
        assert january == pytest.approx(FACTS["monthly_revenue_raw"]["2025-01"])

    def test_plain_rows_are_previewed_not_dumped(self):
        """Модель бачить перші config.PREVIEW_ROWS рядків, повний результат лежить під result_id."""
        data = ok(run_query, table="sales", columns=["order_id", "revenue"], where_clause="month = '2025-11'")

        assert data["row_count"] > config.PREVIEW_ROWS
        assert len(data["rows"]) == config.PREVIEW_ROWS
        assert data["truncated"] is True
        assert set(data["rows"][0]) == {"order_id", "revenue"}

    def test_data_period_via_min_max_date(self):
        first = ok(run_query, table="sales", columns=[], aggregation="MIN(date)")["rows"]
        last = ok(run_query, table="sales", columns=[], aggregation="MAX(date)")["rows"]
        assert [first[0]["value"], last[0]["value"]] == FACTS["date_range"]

    def test_where_filters_rows(self):
        data = ok(run_query, table="sales", columns=[], where_clause="customer = 'TEST'", aggregation="COUNT(*)")
        assert data["rows"] == [{"value": FACTS["data_errors"]["test_orders"]}]

    def test_sql_error_is_reported_not_raised(self):
        """Колонки price немає: SQLite кидає помилку, інструмент повертає її як status=error."""
        response = call(run_query, table="sales", columns=["order_id"], where_clause="price > 5")
        assert response["status"] == "error"
        assert response["error"]

    def test_bad_arguments_are_reported_not_raised(self):
        response = call(run_query, table="sales", columns=["order_id"], where_clause="1=1; DROP TABLE sales")
        assert response["status"] == "error"
