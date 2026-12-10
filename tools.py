import json
import re
import sqlite3

from langchain_core.tools import tool
from pydantic import BaseModel, Field, ValidationError, ValidationInfo, field_validator, model_validator

import config
import db
import result_store

AGG_FUNCTIONS = {
    "numeric": ["SUM", "AVG", "MIN", "MAX"],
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

    table: str = Field(description="Назва таблиці до якої виконується запит. Наприклад 'sales'")
    columns: list[str] = Field(
        description="""
            Перелік колонок для отримання даних. Наприклад (order_id, month, price).
            Без aggregation — колонки для вибірки, порожній список не допускається. 
            З aggregation — колонки групування (GROUP BY), порожній список — один підсумок на всю таблицю
        """,
        default=[],
        validate_default=True,
    )
    aggregation: str | None = Field(
        description="""
            Опис агрегації.  
            Використовуй одну з агрегуючих функцій: SUM/AVG/MIN/MAX - для числових колонок або COUNT для всіх.
            Для COUNT можна використовувати * для підрахунку кількості запитів.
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
        if agg in AGG_FUNCTIONS["numeric"] and field not in config.NUMERIC_COLUMNS:
            raise ValueError(
                f"Функція агрегації {agg} підтримується тільки для числових колонок: {sorted(config.NUMERIC_COLUMNS)}"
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


class DescribeStatsInput(BaseModel):
    result_id: str


class DetectAnomaliesInput(BaseModel):
    result_id: str


class LinearForecastInput(BaseModel):
    result_id: str


class DeleteRecordsInput(BaseModel):
    result_id: str


def _ok(data: dict) -> dict:
    return json.dumps({"status": "ok", "data": data}, ensure_ascii=False)


def _error(message: str) -> dict:
    return json.dumps({"status": "error", "error": message}, ensure_ascii=False)


def _validation_error(e: ValidationError) -> str:
    message = "; ".join([f"{m['loc']}: {m['msg']}" for m in e.errors()])
    return _error(message)


@tool(args_schema=RunQueryInput)
def run_query(
    table: str, columns: list[str] | None = None, where_clause: str | None = None, aggregation: str | None = None
) -> str:
    """
    Виконує SQL запит до бази даних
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


@tool
def describe_stats(input: DescribeStatsInput) -> dict:
    """describe_stats"""
    raise NotImplementedError("Not implemented")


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
