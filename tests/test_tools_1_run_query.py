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


class TestMonthFilter:
    """month — рядок 'YYYY-MM'. Порівняння з повною датою SQL виконує без помилки, але неправильно:
    '2025-01' < '2025-01-01', тож month BETWEEN '2025-01-01' AND '2025-12-31' мовчки губить січень.

    Живий прогін P&E так і втратив січень на першому кроці, а наступні кроки переписали помилку далі.
    Тому _check_where (спільна для run_query і delete_records) відхиляє month у парі з датою YYYY-MM-DD
    і в повідомленні підказує, як правильно.
    """

    @pytest.mark.parametrize(
        "where_clause",
        [
            "month BETWEEN '2025-01-01' AND '2025-12-31'",
            "month >= '2025-01-01'",
            "month = '2025-03-01'",
            "MONTH < '2026-01-01'",  # регістр не має значення
            "month BETWEEN '2025-01' AND '2025-12-31'",  # дата лише в другій межі
            "customer <> 'TEST' AND month <= '2025-06-30'",  # не на початку умови
        ],
    )
    def test_rejects_month_compared_with_full_date(self, where_clause):
        with pytest.raises(ValidationError, match="YYYY-MM"):
            RunQueryInput(table="sales", columns=["month"], aggregation="SUM(revenue)", where_clause=where_clause)

    @pytest.mark.parametrize(
        "where_clause",
        [
            "month = '2025-03'",
            "month BETWEEN '2025-01' AND '2025-12'",
            "month IN ('2025-11', '2025-12')",
            "date BETWEEN '2025-01-01' AND '2025-12-31'",  # повні дати — для date
            "date = '2025-03-21' AND month = '2025-03'",  # дата поруч, але порівнюється з date
        ],
    )
    def test_accepts_month_compared_with_month(self, where_clause):
        RunQueryInput(table="sales", columns=["month"], aggregation="SUM(revenue)", where_clause=where_clause)

    def test_agent_gets_the_hint_not_a_crash(self):
        """Через інструмент — відповідь error з підказкою, а не виняток: агент виправить виклик сам."""
        response = call(
            run_query,
            table="sales",
            columns=["month"],
            aggregation="SUM(revenue)",
            where_clause="month BETWEEN '2025-01-01' AND '2025-12-31'",
        )
        assert response["status"] == "error"
        assert "YYYY-MM" in response["error"]

    def test_delete_records_is_guarded_too(self):
        """Та сама помилка у видаленні позначила б не ті рядки."""
        from tools import DeleteRecordsInput

        with pytest.raises(ValidationError, match="YYYY-MM"):
            DeleteRecordsInput(table="sales", where_clause="month = '2025-06-14'")


class TestColumnValues:
    """region, category, channel — довідники: порівнювати можна лише з тими значеннями, що є в даних.

    Порівняння тексту в SQLite точне, тож category = 'Ноутбуки' (з великої) не збігається ні з чим і
    мовчки змінює результат. Прогін P&E t2 так і залишив помилки в ціні в «очищених» даних.
    _check_where перевіряє літерали після =, !=, <>, IN (...), NOT IN (...) для колонок з
    config.COLUMN_VALUES і в помилці перелічує допустимі значення. LIKE — шаблон, його не перевіряємо.
    """

    def test_config_matches_the_data(self):
        """Список у config — рівно ті значення, що є в таблиці: ні зайвих, ні пропущених."""
        for column, values in config.COLUMN_VALUES.items():
            data = ok(run_query, table="sales", columns=[column], aggregation="COUNT(*)")
            assert sorted(row[column] for row in data["rows"]) == sorted(values), column

    @pytest.mark.parametrize(
        "where_clause",
        [
            "category = 'Ноутбуки'",  # регістр
            "category != 'Ноутбуки'",
            "CATEGORY <> 'ноутбук'",  # однина; регістр назви колонки не має значення
            "region = 'Kyiv'",
            "channel = 'Online'",
            "category IN ('ноутбуки', 'Смартфони')",  # одне значення зі списку чуже
            "category NOT IN ('Ноутбуки')",
            # умова очищення з прогону t2
            "customer != 'TEST' AND ((category = 'Ноутбуки' AND unit_price < 100000) OR (category != 'Ноутбуки'))",
        ],
    )
    def test_rejects_unknown_value(self, where_clause):
        with pytest.raises(ValidationError):
            RunQueryInput(table="sales", columns=["month"], aggregation="SUM(revenue)", where_clause=where_clause)

    @pytest.mark.parametrize(
        "where_clause",
        [
            "category = 'ноутбуки'",
            "category <> 'аксесуари' AND channel = 'online'",
            "region IN ('Київ', 'Львів')",
            "region NOT IN ('Одеса')",
            "category LIKE 'ноут%'",  # шаблон, не значення
            "customer = 'TEST'",  # customer — не довідник
            "row_id IN (SELECT MIN(row_id) FROM sales GROUP BY order_id)",
        ],
    )
    def test_accepts_known_values(self, where_clause):
        RunQueryInput(table="sales", columns=["month"], aggregation="SUM(revenue)", where_clause=where_clause)

    def test_error_names_the_value_and_lists_allowed(self):
        """Модель має з повідомлення зрозуміти, що саме не так і як правильно."""
        with pytest.raises(ValidationError) as error:
            RunQueryInput(
                table="sales", columns=["month"], aggregation="SUM(revenue)", where_clause="category = 'Ноутбуки'"
            )
        message = str(error.value)
        assert "Ноутбуки" in message
        assert all(value in message for value in config.COLUMN_VALUES["category"])

    def test_agent_gets_the_hint_not_a_crash(self):
        response = call(
            run_query, table="sales", columns=["month"], aggregation="SUM(revenue)", where_clause="region = 'Kyiv'"
        )
        assert response["status"] == "error"
        assert "Київ" in response["error"]

    def test_delete_records_is_guarded_too(self):
        """Видалення з чужим значенням нічого б не позначило — і людина підтвердила б порожню дію."""
        from tools import DeleteRecordsInput

        with pytest.raises(ValidationError):
            DeleteRecordsInput(table="sales", where_clause="category = 'Ноутбуки' AND unit_price > 100000")


DUPLICATE_ORDERS = "SELECT order_id FROM sales GROUP BY order_id HAVING COUNT(*) > 1"
KEEP_ONE_COPY = "row_id IN (SELECT MIN(row_id) FROM sales GROUP BY order_id)"


class TestDuplicateFilter:
    """order_id NOT IN (<замовлення-дублі>) виключає не лише зайві копії, а й оригінал.

    Прогони P&E t1 і t4 саме так «очистили» дані: червень вийшов 4 845 860 замість 5 033 930 —
    зникли 9 справжніх замовлень. Рецепт у базі знань був, модель його знайшла і не використала.
    _check_where відхиляє цю конструкцію, а в помилці дає правильну: KEEP_ONE_COPY.
    Сам перелік дублів (order_id IN (...)) — дозволений: так чекліст їх показує.
    """

    @pytest.mark.parametrize(
        "where_clause",
        [
            f"order_id NOT IN ({DUPLICATE_ORDERS})",
            "order_id not in (select order_id from sales group by order_id having count(*) > 1)",
            "ORDER_ID  NOT  IN  ( SELECT order_id FROM sales GROUP BY order_id HAVING COUNT( * )>1 )",
            "order_id NOT IN (SELECT order_id FROM sales GROUP BY order_id HAVING COUNT(*) >= 2)",
            # умова очищення з прогону t4 цілком
            (
                "month BETWEEN '2025-01' AND '2025-12' AND customer <> 'TEST' AND unit_price > 1 AND order_id NOT IN "
                "(SELECT order_id FROM sales GROUP BY order_id HAVING COUNT(*) > 1) AND (category <> 'ноутбуки' "
                "OR unit_price <= 200000)"
            ),
        ],
    )
    def test_rejects_excluding_all_copies(self, where_clause):
        with pytest.raises(ValidationError):
            RunQueryInput(table="sales", columns=["month"], aggregation="SUM(revenue)", where_clause=where_clause)

    @pytest.mark.parametrize(
        "where_clause",
        [
            f"order_id IN ({DUPLICATE_ORDERS})",  # показати дублі — крок чекліста
            KEEP_ONE_COPY,
            f"customer <> 'TEST' AND {KEEP_ONE_COPY}",
            # умова видалення з демо del2: зайві копії, оригінали лишаються
            f"row_id NOT IN (SELECT MIN(row_id) FROM sales GROUP BY order_id) AND order_id IN ({DUPLICATE_ORDERS})",
        ],
    )
    def test_accepts_listing_duplicates_and_keeping_one_copy(self, where_clause):
        RunQueryInput(table="sales", columns=["month"], aggregation="SUM(revenue)", where_clause=where_clause)

    def test_error_gives_the_recipe(self):
        """Модель має з повідомлення дізнатися, як правильно, — як із month."""
        response = call(
            run_query,
            table="sales",
            columns=["month"],
            aggregation="SUM(revenue)",
            where_clause=f"order_id NOT IN ({DUPLICATE_ORDERS})",
        )
        assert response["status"] == "error"
        assert "MIN(row_id)" in response["error"]

    def test_recipe_gives_the_clean_june(self):
        """Підказка з помилки справді правильна: у червні лише дублі, і рецепт дає чистий червень."""
        data = ok(
            run_query,
            table="sales",
            columns=["month"],
            aggregation="SUM(revenue)",
            where_clause=f"month = '2025-06' AND {KEEP_ONE_COPY}",
        )
        assert data["rows"][0]["value"] == pytest.approx(FACTS["monthly_revenue_clean"]["2025-06"], abs=1)

    def test_delete_records_is_guarded_too(self):
        """Видалення з цією умовою позначило б усе, крім дублів, — майже всю таблицю."""
        from tools import DeleteRecordsInput

        with pytest.raises(ValidationError):
            DeleteRecordsInput(table="sales", where_clause=f"order_id NOT IN ({DUPLICATE_ORDERS})")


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
