import json
import re
import sqlite3
from math import sqrt
from typing import ClassVar, Literal

from langchain_core.tools import tool
from pydantic import BaseModel, Field, ValidationError, ValidationInfo, field_validator, model_validator

import config
import db
import result_store

AGG_FUNCTIONS = {
    "numeric": ["SUM", "AVG", "MIN", "MAX"],
    "dates": ["MIN", "MAX"],
    "all": ["SUM", "AVG", "MIN", "MAX", "COUNT"],
    "only_*": ["COUNT"],
}
AGGREGATION_PATTERN = re.compile(r"(\w+)\((\*|\w+)\)")
FORBIDDEN_WHERE = re.compile(
    r";|--|/\*|\b(DROP|DELETE|UPDATE|INSERT|ALTER|CREATE|REPLACE|ATTACH|DETACH|PRAGMA)\b",
    re.IGNORECASE,
)


class RunQueryInput(BaseModel):
    """Параметри для виконання запиту"""

    table: str = Field(description=f"Назва таблиці. Доступні: {', '.join(config.TABLES)}")
    columns: list[str] = Field(
        description=f"""
            Перелік колонок для отримання даних. Доступні поля для кожної таблиці:
            {"; ".join(t + ": " + ", ".join(cols) for t, cols in config.TABLES.items())}
            Числові колонки (для SUM/AVG/MIN/MAX): {", ".join(sorted(config.NUMERIC_COLUMNS))}
            Колонки з датами у форматі ISO (для MIN/MAX): {", ".join(sorted(config.DATE_COLUMNS))}
            Без aggregation — колонки для вибірки, порожній список не допускається. 
            З aggregation — колонки групування (GROUP BY), порожній список — один підсумок на всю таблицю.
            При агрегації сортування іде в порядку колонок агрегації, без агрегації - дані сортуються за row_id.
        """,
        default=[],
        validate_default=True,
    )
    aggregation: str | None = Field(
        description="""
            Опис агрегації.  
            Використовуй одну з агрегуючих функцій:
            - SUM/AVG — для числових колонок;
            - MIN/MAX — для числових колонок і колонок з датами
              (MIN(date) і MAX(date) — найраніша й найпізніша дата, тобто період даних);
            - COUNT — для будь-якої колонки; COUNT(*) — кількість рядків.
            Вкажи та в дужках назву колонки, по якої використовувати підрахунок. 
            Можна робити ТІЛЬКИ одну агрегацію за виклик.
            Наприклад SUM(revenue). 
            Якщо не передавати параметр aggregation, агрегація не виконується.
        """,
        default=None,
    )
    where_clause: str | None = Field(
        description="""
            Умови відбору даних з таблиці. 
            Використовуй конструкцію 'поле', спосіб відбору, значення.
            Наприклад: 
            - region = 'Київ'
            - revenue > 0
            Заборонено використовувати інші команди SQL

        """,
        default=None,
    )

    @field_validator("table")
    @classmethod
    def validate_table(cls, v: str) -> str:
        v_normilized = v.strip().lower()
        if v_normilized not in config.TABLES:
            raise ValueError(f"Таблиця {v} не підтримується")

        return v_normilized

    @field_validator("columns")
    @classmethod
    def validate_columns(cls, v: list, info: ValidationInfo) -> list:
        fields = [f.strip().lower() for f in v]
        table = info.data.get("table")
        if table is None:
            return fields
        for field in fields:
            if field not in config.TABLES[table]:
                raise ValueError(f"Колонки {field} не існує в таблиці {table}")
        return fields

    @field_validator("aggregation")
    @classmethod
    def validate_aggregation(cls, v: str | None, info: ValidationInfo) -> str | None:

        if v is None:
            return v

        m = AGGREGATION_PATTERN.fullmatch(v)
        if m is None:
            raise ValueError(f"Неправильний опис агрегації: {v}")

        agg, field = m.group(1).strip().upper(), m.group(2).strip().lower()
        if field == "*" and agg not in AGG_FUNCTIONS["only_*"]:
            raise ValueError(f"Агрегація * підтримується тільки для функцій: {AGG_FUNCTIONS['only_*']}")
        if agg not in AGG_FUNCTIONS["all"]:
            raise ValueError(f"Функція агрегації {agg} не підтримується")

        allowed = field in config.NUMERIC_COLUMNS or (agg in AGG_FUNCTIONS["dates"] and field in config.DATE_COLUMNS)
        if agg != "COUNT" and not allowed:
            allowed_columns = sorted(config.NUMERIC_COLUMNS)
            if agg in AGG_FUNCTIONS["dates"]:
                allowed_columns += sorted(config.DATE_COLUMNS)
            raise ValueError(
                f"Функція агрегації {agg} не застосовується до {field}. Дозволені колонки: {allowed_columns}"
            )

        table = info.data.get("table")
        if table is None:
            return agg + "(" + field + ")"
        if field != "*" and field not in config.TABLES[table]:
            raise ValueError(f"Колонки {field} не існує в таблиці {table}")

        return agg + "(" + field + ")"

    @field_validator("where_clause")
    @classmethod
    def validate_where_clause(cls, v: str) -> str | None:
        if v is None:
            return v
        m = FORBIDDEN_WHERE.search(v)
        if m:
            raise ValueError(f"Заборонено в умові: {m.group(0)!r}")
        return v

    @model_validator(mode="after")
    def validate_columns_or_aggregation(self):
        if not (self.columns or self.aggregation):
            raise ValueError("Повина вказати хоча б одну колонку або агрегацію")
        return self


class _AnalysisInput(BaseModel):
    """Спільне для інструментів аналізу: числа приходять АБО напряму, АБО через result_id з run_query."""

    INLINE_FIELD: ClassVar[str] = "values"
    MIN_VALUES: ClassVar[int] = 2

    result_id: str | None = Field(
        default=None,
        description=(
            "result_id з відповіді run_query (запит з aggregation). "
            "Передавай його замість того, щоб переписувати числа з прев'ю."
        ),
    )

    @field_validator("result_id")
    @classmethod
    def validate_result_id(cls, v: str | None) -> str | None:
        if v is None:
            return v
        m = result_store.RESULT_ID_PATTERN.fullmatch(v)
        if m is None:
            raise ValueError(
                f"Неправильний result_id {v!r}: очікується формат r_ і 8 символів, як у відповіді run_query"
            )
        return v

    @model_validator(mode="after")
    def validate_one_source(self):
        inline = getattr(self, self.INLINE_FIELD)  # значення поля, чия назва записана в INLINE_FIELD
        if inline is None and self.result_id is None:
            raise ValueError(f"Не передано даних для розрахунку. Передай або result_id, або {self.INLINE_FIELD}")
        if inline is not None and self.result_id is not None:
            raise ValueError(f"Передано і result_id, і {self.INLINE_FIELD} — потрібне щось одне")
        if isinstance(inline, list) and len(inline) < self.MIN_VALUES:
            raise ValueError(f"Для розрахунку потрібно щонайменше {self.MIN_VALUES} значень, передано {len(inline)}.")
        return self


def _load_series(values: list[float] | None, result_id: str | None) -> tuple[list, list[float]]:
    """Ряд для аналізу: (мітки, значення) — з переданих чисел або з результату run_query.

    ValueError з поясненням для агента, якщо ряд отримати не можна.
    """
    if values is not None:
        return (list(range(len(values))), values)
    elif result_id is not None:
        try:
            stored = result_store.load(result_id)
        except KeyError:
            raise ValueError(f"Результат {result_id} не знайдено: спершу виконай run_query") from None
        except ValueError:
            raise ValueError(f"Не вдалося завантажити результат {result_id}") from None
        value_column = stored.get("value_column")
        if value_column is None:
            raise ValueError(
                f"Результат {result_id} без aggregation: для аналізу потрібен run_query з aggregation "
                "(числа будуть у колонці value)"
            )
        label = next((c for c in stored["columns"] if c != "value"), None)
        if label is None:  # немає групування — мітки за позицією
            labels = list(range(len(stored["rows"])))
        else:
            labels = [r[label] for r in stored["rows"]]
        rows = [r["value"] for r in stored["rows"]]
        if _has_non_numbers(rows):
            raise ValueError(f"Значення в {result_id} не числові: аналіз можливий лише для числових агрегатів")
        return (labels, rows)
    raise ValueError("Не передано ні значень, ні result_id")


class DescribeStatsInput(_AnalysisInput):
    INLINE_FIELD: ClassVar[str] = "data_json"

    data_json: str | None = Field(
        default=None,
        description='Числа напряму: рядок JSON зі списком, наприклад "[120.5, 98, 143]". Лише для кількох чисел.',
    )

    @field_validator("data_json")
    @classmethod
    def validate_data_json(cls, v: str | None) -> str | None:
        if v is None:
            return v
        try:
            items = json.loads(v)
        except json.JSONDecodeError:
            raise ValueError('data_json — не JSON; очікується рядок на кшталт "[1, 2, 3]"') from None
        if not isinstance(items, list):
            raise ValueError('data_json має бути списком чисел, наприклад "[1, 2, 3]"')  # noqa: TRY004
        if len(items) < cls.MIN_VALUES:
            raise ValueError(f"Для статистики потрібно щонайменше {cls.MIN_VALUES} значень, передано {len(items)}")
        if _has_non_numbers(items):
            raise ValueError("data_json має містити лише числа")
        return v


class DetectAnomaliesInput(_AnalysisInput):
    MIN_VALUES: ClassVar[int] = 3

    values: list[float] | None = Field(default=None, description=...)
    method: Literal["zscore", "iqr"] = Field(default="zscore", description=...)


class LinearForecastInput(_AnalysisInput):
    values: list[float] | None = Field(default=None, description=...)
    periods_ahead: int = Field(default=3, ge=1, le=12, description=...)


class DeleteRecordsInput(BaseModel):
    result_id: str


def _has_non_numbers(items: list) -> bool:
    return any(not isinstance(r, float | int) or isinstance(r, bool) for r in items)


def _ok(data: dict) -> str:
    return json.dumps({"status": "ok", "data": data}, ensure_ascii=False)


def _error(message: str) -> str:
    return json.dumps({"status": "error", "error": message}, ensure_ascii=False)


def _field_name(loc: tuple) -> str:
    """('where_clause',) → 'where_clause'; () → 'запит' (помилка model_validator, без поля)."""
    return ".".join(str(p) for p in loc) or "запит"


def _validation_error(e: ValidationError) -> str:
    message = "; ".join([f"{_field_name(m['loc'])}: {m['msg']}" for m in e.errors()])
    return _error(message)


@tool(args_schema=RunQueryInput)
def run_query(
    table: str, columns: list[str] | None = None, where_clause: str | None = None, aggregation: str | None = None
) -> str:
    """
    Виконує SELECT: SQL запит до бази даних.
    Можна передати: таблицю для отримання даних, поля для вибору, поля агрегації з функціями, умову відбору.
    У відповіді буде: result_id, кількість рядків в отриманому результаті, 'прев'ю' - перші кілька рядків.
    Якщо у відповіді більше даних ніж в прев'ю, ознака truncated буде мати True значення.
    Якщо використовувати інші інструменти, потрібно передавати result_id, а не дані з 'прев'ю'.
    Аналізувати можна агреговані дані з колонки value.
    """

    sql_query = ""
    if columns:
        sql_query = "SELECT " + ",".join(columns)

    if aggregation:
        value_column = "value"
        if sql_query:
            sql_query += ", " + aggregation + " AS value"
        else:
            sql_query = "SELECT " + aggregation + " AS value"
    else:
        value_column = None
    sql_query += " FROM " + table
    if where_clause:
        sql_query += " WHERE " + where_clause
    if aggregation and columns:
        sql_query += " GROUP BY " + ",".join(columns)
    if columns and aggregation:
        sql_query += " ORDER BY " + ",".join(columns)
    elif columns:
        sql_query += " ORDER BY row_id"

    conn = db.connect()
    try:
        cursor = conn.execute(sql_query)
        columns_result = [d[0] for d in cursor.description]
        rows_result = [dict(row) for row in cursor.fetchall()]
        result = {
            "result_id": result_store.save(sql_query, columns_result, rows_result, value_column),
            "row_count": len(rows_result),
            "columns": columns_result,
            "rows": rows_result[: config.PREVIEW_ROWS],
            "truncated": len(rows_result) > config.PREVIEW_ROWS,
        }
    except sqlite3.Error as e:
        return _error(f"Помилка SQL: {e}. Запит: {sql_query}")
    finally:
        conn.close()

    return _ok(result)


run_query.handle_validation_error = _validation_error


@tool(args_schema=DescribeStatsInput)
def describe_stats(data_json: str | None = None, result_id: str | None = None) -> str:
    """Описова статистика ряду чисел: count, mean, median, std, min, max.

    Джерело даних — щось одне:
    - result_id з відповіді run_query (запит з aggregation) — основний спосіб для даних з бази;
    - data_json — рядок JSON зі списком чисел, лише коли чисел кілька.
    std — генеральне стандартне відхилення (ділення на n). Аналізуються лише числові значення.
    """
    values = json.loads(data_json) if data_json is not None else None
    try:
        _, values = _load_series(values, result_id)
    except ValueError as e:
        return _error(str(e))

    n_values = len(values)
    s_values = sum(values)
    mean = s_values / n_values
    values_sorted = sorted(values)
    if n_values % 2 == 0:
        median = (values_sorted[n_values // 2] + values_sorted[n_values // 2 - 1]) / 2
    else:
        median = values_sorted[n_values // 2]
    std = sqrt(sum([(v - mean) ** 2 for v in values]) / n_values)

    return _ok(
        {
            "count": n_values,
            "mean": mean,
            "median": median,
            "std": std,
            "min": min(values),
            "max": max(values),
        }
    )


describe_stats.handle_validation_error = _validation_error


@tool
def detect_anomalies(input: DetectAnomaliesInput) -> dict:
    """detect_anomalies"""
    raise NotImplementedError("Not implemented")


@tool
def linear_forecast(input: LinearForecastInput) -> dict:
    """linear_forecast"""
    raise NotImplementedError("Not implemented")


@tool
def delete_records(input: DeleteRecordsInput) -> dict:
    """delete_records"""
    raise NotImplementedError("Not implemented")
