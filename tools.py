"""Інструменти агента-аналітика продажів.

Кожен інструмент — @tool з Pydantic-схемою аргументів і повертає рядок JSON:
{"status": "ok", "data": {...}} або {"status": "error", "error": "..."}.
Помилки не кидаються назовні: агент читає їх як звичайну відповідь і виправляє виклик.

Порядок модуля: константи → відповіді (конверт) → математика → дані для аналізу → перевірки аргументів → схеми → інструменти.
"""

import json
import re
import sqlite3
from math import modf, sqrt
from typing import ClassVar, Literal

from langchain_core.tools import tool
from pydantic import BaseModel, Field, ValidationError, ValidationInfo, field_validator, model_validator

import config
import db
import result_store

# --- Константи --------------------------------------------------------------------------------------

# Агрегації run_query: яка функція до яких колонок застосовна.
AGG_FUNCTIONS = {
    "numeric": ["SUM", "AVG", "MIN", "MAX"],  # по числових колонках
    "dates": ["MIN", "MAX"],  # ще й по датах: ISO-текст упорядковується як дата
    "all": ["SUM", "AVG", "MIN", "MAX", "COUNT"],
    "only_*": ["COUNT"],  # COUNT(*) — кількість рядків
}
# Форма агрегації: ФУНКЦІЯ(колонка) або ФУНКЦІЯ(*); зміст перевіряє вже Python.
AGGREGATION_PATTERN = re.compile(r"(\w+)\((\*|\w+)\)")
# Чорний список для where_clause: кінець запиту, коментарі та команди, що змінюють дані чи базу.
# Справжня гарантія — PRAGMA query_only у db.connect(); цей список дає агенту зрозуміле пояснення.
FORBIDDEN_WHERE = re.compile(
    r";|--|/\*|\b(DROP|DELETE|UPDATE|INSERT|ALTER|CREATE|REPLACE|ATTACH|DETACH|PRAGMA)\b",
    re.IGNORECASE,
)
# month — рядок 'YYYY-MM': порівняння з повною датою SQL виконує, але '2025-01' < '2025-01-01',
# тож місяць мовчки випадає. Ловимо month у парі з літералом 'YYYY-MM-DD'.
MONTH_VS_FULL_DATE = re.compile(
    r"\bmonth\s*(?:=|<>|!=|<=|>=|<|>)\s*'\d{4}-\d{2}-\d{2}'"  # month <оператор> 'YYYY-MM-DD'
    r"|\bmonth\s+between\s+'\d{4}-\d{2}-\d{2}'\s+and\s+'[^']*'"  # month BETWEEN 'YYYY-MM-DD' AND ...
    r"|\bmonth\s+between\s+'[^']*'\s+and\s+'\d{4}-\d{2}-\d{2}'",  # month BETWEEN ... AND 'YYYY-MM-DD'
    re.IGNORECASE,
)

# order_id NOT IN (<замовлення, що повторюються>) виключає не лише зайві копії, а й оригінал: справжні
# замовлення зникають. Прогони P&E t1 і t4 так «очистили» дані — червень на 188 070 грн менший.
# Перелік дублів (order_id IN (...) без NOT) дозволений: так чекліст їх показує.
ALL_DUPLICATE_COPIES = re.compile(
    r"\border_id\s+not\s+in\s*\(\s*select\s+order_id\s+from\s+sales\s+group\s+by\s+order_id\s+"
    r"having\s+count\(\s*\*\s*\)\s*(?:>\s*1|>=\s*2)\s*\)",
    re.IGNORECASE,
)

# Колонки-довідники (region, category, channel) порівнюються лише з тими значеннями, що є в даних.
# Порівняння тексту в SQLite точне, а COLLATE NOCASE кирилиці не знає: умова category = 'Ноутбуки'
# не збігається ні з чим і мовчки змінює результат (прогін P&E t2 так залишив помилки в ціні
# в «очищених» даних). Назви колонок — з config.COLUMN_VALUES, щоб шаблони не розійшлися з довідником.
_LOOKUP_COLUMNS = "|".join(config.COLUMN_VALUES)  # "region|category|channel"

# колонка <оператор> 'значення': findall дає пари (колонка, значення)
LOOKUP_COMPARISON = re.compile(
    rf"\b({_LOOKUP_COLUMNS})\s*(?:=|!=|<>)\s*'([^']*)'",
    re.IGNORECASE,
)

# колонка [NOT] IN (...): findall дає пари (колонка, вміст дужок одним рядком);
# окремі значення з вмісту дістає _lookup_values. Підзапит IN (SELECT ...) літералів не має — нічого не дасть
IN_LIST = re.compile(
    rf"\b({_LOOKUP_COLUMNS})\s+(?:not\s+)?in\s*\(([^)]*)\)",
    re.IGNORECASE,
)

Z_THRESHOLD = 3.0  # |z| > 3 — викид (правило трьох сигм)
IQR_K = 1.5  # за межами [Q1 − 1.5·IQR, Q3 + 1.5·IQR] — викид (правило Тьюкі)


# --- Відповіді інструментів -------------------------------------------------------------------------


def _ok(data: dict) -> str:
    return json.dumps({"status": "ok", "data": data}, ensure_ascii=False)


def _error(message: str) -> str:
    return json.dumps({"status": "error", "error": message}, ensure_ascii=False)


def _field_name(loc: tuple) -> str:
    """('where_clause',) → 'where_clause'; () → 'запит' (помилка model_validator, без поля)."""
    return ".".join(str(p) for p in loc) or "запит"


def _validation_error(e: ValidationError) -> str:
    """Помилки схеми → той самий конверт, що й решта помилок (handle_validation_error інструментів)."""
    message = "; ".join(f"{_field_name(err['loc'])}: {err['msg']}" for err in e.errors())
    return _error(message)


# --- Математика (руками, без numpy) -----------------------------------------------------------------


def _mean(values: list[float]) -> float:
    return sum(values) / len(values)


def _median(values: list[float]) -> float:
    values_sorted = sorted(values)
    middle = len(values_sorted) // 2
    if len(values_sorted) % 2 == 0:
        return (values_sorted[middle - 1] + values_sorted[middle]) / 2
    return values_sorted[middle]


def _pstdev(values: list[float]) -> float:
    """Генеральне стандартне відхилення: ділення на n, не на n − 1."""
    mean = _mean(values)
    return sqrt(sum((v - mean) ** 2 for v in values) / len(values))


def _quantile(values: list[float], q: float) -> float:
    """Квантиль методом exclusive (як statistics.quantiles за замовчуванням).

    Позиція p = q·(n + 1) рахується з одиниці; дробова частина — крок до наступного елемента.
    """
    values_sorted = sorted(values)
    d, j = modf(q * (len(values_sorted) + 1))
    j = int(j)
    if d == 0:  # позиція рівно на елементі; на останньому сусіда праворуч немає
        return values_sorted[j - 1]
    return values_sorted[j - 1] + d * (values_sorted[j] - values_sorted[j - 1])


# --- Дані для аналізу -------------------------------------------------------------------------------


def _has_non_numbers(items: list) -> bool:
    """True, якщо серед елементів є не число. bool — підклас int, тому виключається окремо."""
    return any(not isinstance(item, float | int) or isinstance(item, bool) for item in items)


def _load_series(values: list[float] | None, result_id: str | None, min_values: int) -> tuple[list, list[float]]:
    """Ряд для аналізу: (мітки, значення) — з переданих чисел або з результату run_query.

    Мітки: для чисел напряму — позиції 0, 1, 2…; для result_id — значення колонки групування
    (місяць, дата), а без групування — знову позиції.
    ValueError з поясненням для агента, якщо ряд отримати не можна.
    """
    if values is not None:  # довжину вже перевірила схема (validate_one_source / validate_data_json)
        return list(range(len(values))), values

    if result_id is None:
        raise ValueError("Не передано ні значень, ні result_id")

    try:
        stored = result_store.load(result_id)
    except KeyError:
        raise ValueError(f"Результат {result_id} не знайдено: спершу виконай run_query") from None
    except ValueError:
        raise ValueError(f"Не вдалося завантажити результат {result_id}") from None

    if stored.get("value_column") is None:
        raise ValueError(
            f"Результат {result_id} без aggregation: для аналізу потрібен run_query з aggregation "
            "(числа будуть у колонці value)"
        )

    label_column = next((c for c in stored["columns"] if c != "value"), None)
    if label_column is None:  # немає групування — мітки за позицією
        labels = list(range(len(stored["rows"])))
    else:
        labels = [row[label_column] for row in stored["rows"]]
    numbers = [row["value"] for row in stored["rows"]]
    if _has_non_numbers(numbers):
        raise ValueError(f"Значення в {result_id} не числові: аналіз можливий лише для числових агрегатів")
    if len(numbers) < min_values:
        raise ValueError(
            f"Результат {result_id} містить {len(numbers)} значення, а потрібно щонайменше {min_values}. "
            "Згрупуй дані дрібніше (наприклад columns=['month']) або послаб умову where_clause."
        )
    return labels, numbers


# --- Перевірки аргументів ---------------------------------------------------------------------------


def _check_table(v: str) -> str:
    """Нормалізує і перевіряє; ValueError, якщо таблиці немає"""
    normalized = v.strip().lower()
    if normalized not in config.TABLES:
        raise ValueError(f"Таблиця {v} не підтримується. Доступні: {', '.join(config.TABLES)}")
    return normalized


def _lookup_values(v: str) -> list[tuple[str, str]]:
    """Пари (колонка, значення) для довідників: з порівнянь і зі списків IN (...).

    Назва колонки — як у тексті умови (може бути CATEGORY), тож перед пошуком у config — .lower().
    """
    pairs = LOOKUP_COMPARISON.findall(v)
    for column, items in IN_LIST.findall(v):
        # другий прохід: зі "'ноутбуки', 'Смартфони'" — окремі значення без лапок і пробілів
        pairs += [(column, val) for val in re.findall(r"'([^']*)'", items)]
    return pairs


def _check_where(v: str) -> str:
    """Перевіряє умову WHERE; ValueError з поясненням, що не так і як правильно.

    Спільна для run_query і delete_records. Чотири перевірки:
    - FORBIDDEN_WHERE — небезпечні конструкції (друга команда, коментар, зміна даних);
    - MONTH_VS_FULL_DATE — month у парі з повною датою: SQL виконає, але загубить місяць;
    - ALL_DUPLICATE_COPIES — виключення всіх копій дублів: SQL виконає, але зникнуть і оригінали;
    - довідники — значення region/category/channel, якого немає в даних: SQL виконає, але нічого не знайде.
    Три останні ловлять запити, що працюють без помилки, але рахують не те. Текст помилки читає модель,
    тож він каже, як виправити виклик.
    """
    m = FORBIDDEN_WHERE.search(v)
    if m:
        raise ValueError(f"Заборонено в умові: {m.group(0)!r}")

    if MONTH_VS_FULL_DATE.search(v):
        raise ValueError("month має формат YYYY-MM: порівнюй з місяцем ('2025-01') або фільтруй за date ('2025-01-01')")

    if ALL_DUPLICATE_COPIES.search(v):
        raise ValueError(
            "умова виключає оригінали разом з дублями. Щоб залишити одну копію: "
            "row_id IN (SELECT MIN(row_id) FROM sales GROUP BY order_id)"
        )

    for column, val in _lookup_values(v):
        if val not in config.COLUMN_VALUES[column.lower()]:
            allowed = ", ".join(config.COLUMN_VALUES[column.lower()])
            raise ValueError(f"У колонці {column} немає значення {val!r}. Є: {allowed}")

    return v


# --- Схеми аргументів -------------------------------------------------------------------------------


class RunQueryInput(BaseModel):
    """Аргументи run_query. Три шари захисту: білий список (table, columns, aggregation),
    чорний список (where_clause) і з'єднання лише для читання в db.connect()."""

    table: str = Field(description=f"Назва таблиці. Доступні: {', '.join(config.TABLES)}")
    columns: list[str] = Field(
        default=[],
        validate_default=True,
        description=(
            "Колонки. Доступні: "
            + "; ".join(f"{t}: {', '.join(cols)}" for t, cols in config.TABLES.items())
            + f". Числові (для SUM/AVG/MIN/MAX): {', '.join(sorted(config.NUMERIC_COLUMNS))}."
            + f" Дати у форматі ISO (для MIN/MAX): {', '.join(sorted(config.DATE_COLUMNS))}."
            + " Без aggregation — колонки для вибірки, порожній список не допускається; рядки йдуть за row_id."
            + " З aggregation — колонки групування (GROUP BY), результат упорядкований за ними;"
            + " порожній список — один підсумок на всю таблицю."
        ),
    )
    aggregation: str | None = Field(
        default=None,
        description=(
            "Одна агрегація за виклик у формі ФУНКЦІЯ(колонка), наприклад SUM(revenue). "
            "SUM/AVG — для числових колонок; MIN/MAX — для числових і дат "
            "(MIN(date) і MAX(date) дають період даних); COUNT — для будь-якої колонки, COUNT(*) — кількість рядків. "
            "Результат агрегації — у колонці value. Без aggregation — звичайна вибірка рядків."
        ),
    )
    where_clause: str | None = Field(
        default=None,
        description=(
            "Умова відбору без слова WHERE: колонка, оператор, значення; кілька умов — через AND/OR. "
            "Наприклад: region = 'Київ'; date BETWEEN '2025-11-01' AND '2025-11-30'. "
            "Інші команди SQL, ';' і коментарі заборонені."
        ),
    )

    @field_validator("table")
    @classmethod
    def validate_table(cls, v: str) -> str:
        return _check_table(v)

    @field_validator("columns")
    @classmethod
    def validate_columns(cls, v: list, info: ValidationInfo) -> list:
        fields = [f.strip().lower() for f in v]
        table = info.data.get("table")
        if table is None:  # таблиця не пройшла перевірку — її помилка вже записана
            return fields
        for field in fields:
            if field not in config.TABLES[table]:
                raise ValueError(f"Колонки {field} немає в таблиці {table}")
        return fields

    @field_validator("aggregation")
    @classmethod
    def validate_aggregation(cls, v: str | None, info: ValidationInfo) -> str | None:
        if v is None:
            return v

        m = AGGREGATION_PATTERN.fullmatch(v)
        if m is None:
            raise ValueError(f"Неправильний опис агрегації: {v}. Очікується ФУНКЦІЯ(колонка), наприклад SUM(revenue)")

        # Спершу перевірки, яким таблиця не потрібна: тоді агент побачить їх разом з помилкою таблиці.
        agg, field = m.group(1).upper(), m.group(2).lower()
        if field == "*" and agg not in AGG_FUNCTIONS["only_*"]:
            raise ValueError(f"* підтримується тільки у функціях: {AGG_FUNCTIONS['only_*']}")
        if agg not in AGG_FUNCTIONS["all"]:
            raise ValueError(f"Функція агрегації {agg} не підтримується. Доступні: {AGG_FUNCTIONS['all']}")

        allowed = field in config.NUMERIC_COLUMNS or (agg in AGG_FUNCTIONS["dates"] and field in config.DATE_COLUMNS)
        if agg != "COUNT" and not allowed:
            allowed_columns = sorted(config.NUMERIC_COLUMNS)
            if agg in AGG_FUNCTIONS["dates"]:
                allowed_columns += sorted(config.DATE_COLUMNS)
            raise ValueError(
                f"Функція агрегації {agg} не застосовується до {field}. Дозволені колонки: {allowed_columns}"
            )

        table = info.data.get("table")
        if table is not None and field != "*" and field not in config.TABLES[table]:
            raise ValueError(f"Колонки {field} немає в таблиці {table}")

        return f"{agg}({field})"

    @field_validator("where_clause")
    @classmethod
    def validate_where_clause(cls, v: str | None) -> str | None:
        if v is None:
            return v
        return _check_where(v)

    @model_validator(mode="after")
    def validate_columns_or_aggregation(self):
        if not (self.columns or self.aggregation):
            raise ValueError("Потрібно вказати хоча б одну колонку або aggregation")
        return self


class _AnalysisInput(BaseModel):
    """Спільне для інструментів аналізу: числа приходять АБО напряму, АБО через result_id з run_query.

    Нащадок повідомляє базі, як називається його поле з числами (INLINE_FIELD) і скільки їх треба (MIN_VALUES).
    ClassVar — щоб Pydantic не зробив із цих налаштувань поля, які модель могла б надіслати.
    """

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
        if result_store.RESULT_ID_PATTERN.fullmatch(v) is None:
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
        # Довжину рядка data_json перевіряє його власний валідатор; тут — лише списки.
        if isinstance(inline, list) and len(inline) < self.MIN_VALUES:
            raise ValueError(f"Для розрахунку потрібно щонайменше {self.MIN_VALUES} значень, передано {len(inline)}")
        return self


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

    values: list[float] | None = Field(
        default=None,
        description="Числа напряму, щонайменше 3, наприклад [10.7, 20.2, 300.5]. Лише для кількох чисел.",
    )
    method: Literal["zscore", "iqr"] = Field(
        default="zscore",
        description=(
            "zscore — відстань від середнього в стандартних відхиленнях (викид, якщо |z| > 3); "
            "добре для симетричних даних, але сильні викиди самі роздувають std. "
            "iqr — межі за квартилями Q1 − 1.5·IQR і Q3 + 1.5·IQR; стійкий до самих викидів, "
            "зазвичай знаходить більше підозрілих точок."
        ),
    )


class LinearForecastInput(_AnalysisInput):
    values: list[float] | None = Field(
        default=None,
        description="Числа напряму в хронологічному порядку, щонайменше 2. Лише для кількох чисел.",
    )
    periods_ahead: int = Field(
        default=3,
        ge=1,
        le=12,
        description="На скільки періодів уперед прогнозувати (1–12); період — той самий, що в ряді (місяць, день).",
    )


class DeleteRecordsInput(BaseModel):
    table: str = Field(description=f"Назва таблиці. Доступні: {', '.join(config.TABLES)}")
    where_clause: str = Field(
        description=(
            "Умова відбору без слова WHERE: колонка, оператор, значення; кілька умов — через AND/OR. "
            "Наприклад: region = 'Київ'; date BETWEEN '2025-11-01' AND '2025-11-30'. "
            "Інші команди SQL, ';' і коментарі заборонені. "
            "Обов'язкове заповнення. Видалення даних без відбору заборонено."
        ),
    )

    @field_validator("table")
    @classmethod
    def validate_table(cls, v: str) -> str:
        return _check_table(v)

    @field_validator("where_clause")
    @classmethod
    def validate_where_clause(cls, v: str) -> str:
        if not v.strip():
            raise ValueError("Заборонено робити видалення без вказання умови")
        return _check_where(v)


# --- Інструменти ------------------------------------------------------------------------------------


@tool(args_schema=RunQueryInput)
def run_query(
    table: str, columns: list[str] | None = None, where_clause: str | None = None, aggregation: str | None = None
) -> str:
    """SQL-запит SELECT до бази продажів: вибірка рядків або одна агрегація з групуванням.

    Відповідь: result_id, row_count, columns і прев'ю — перші кілька рядків
    (truncated = true, якщо рядків більше, ніж у прев'ю).
    Для describe_stats, detect_anomalies і linear_forecast передавай result_id запиту з aggregation,
    а не числа з прев'ю: повний результат лежить під result_id, числа — в колонці value.
    """
    columns = columns or []
    select = list(columns)
    if aggregation:
        select.append(f"{aggregation} AS value")
    sql_query = f"SELECT {', '.join(select)} FROM {table}"
    if where_clause:
        sql_query += f" WHERE {where_clause}"
    if aggregation and columns:
        sql_query += f" GROUP BY {', '.join(columns)} ORDER BY {', '.join(columns)}"
    elif columns:
        sql_query += " ORDER BY row_id"  # сирі рядки — у порядку файлу

    conn = db.connect()
    try:
        cursor = conn.execute(sql_query)
        result_columns = [d[0] for d in cursor.description]  # імена колонок є, навіть якщо рядків 0
        rows = [dict(row) for row in cursor.fetchall()]
    except sqlite3.Error as e:
        return _error(f"Помилка SQL: {e}. Запит: {sql_query}")
    finally:
        conn.close()

    # Зберігаємо ВСІ рядки, моделі віддаємо лише прев'ю.
    result_id = result_store.save(sql_query, result_columns, rows, "value" if aggregation else None)
    return _ok(
        {
            "result_id": result_id,
            "row_count": len(rows),
            "columns": result_columns,
            "rows": rows[: config.PREVIEW_ROWS],
            "truncated": len(rows) > config.PREVIEW_ROWS,
        }
    )


@tool(args_schema=DescribeStatsInput)
def describe_stats(data_json: str | None = None, result_id: str | None = None) -> str:
    """Описова статистика ряду чисел: count, mean, median, std, min, max.

    Джерело даних — щось одне:
    - result_id з відповіді run_query (запит з aggregation) — основний спосіб для даних з бази;
    - data_json — рядок JSON зі списком чисел, лише коли чисел кілька.
    std — генеральне стандартне відхилення (ділення на n). Аналізуються лише числові значення.
    """
    values = json.loads(data_json) if data_json is not None else None  # схема вже перевірила, що це список чисел
    try:
        _, values = _load_series(values, result_id, DescribeStatsInput.MIN_VALUES)
    except ValueError as e:
        return _error(str(e))

    return _ok(
        {
            "count": len(values),
            "mean": _mean(values),
            "median": _median(values),
            "std": _pstdev(values),
            "min": min(values),
            "max": max(values),
        }
    )


@tool(args_schema=DetectAnomaliesInput)
def detect_anomalies(
    values: list[float] | None = None, result_id: str | None = None, method: Literal["zscore", "iqr"] = "zscore"
) -> str:
    """Пошук викидів (аномалій) у ряді чисел методом zscore або iqr.

    Джерело даних — щось одне:
    - result_id з відповіді run_query (запит з aggregation) — основний спосіб для даних з бази;
    - values — список чисел, лише коли чисел кілька.
    Методи: zscore — |x − mean| / std > 3; iqr — x поза [Q1 − 1.5·IQR, Q3 + 1.5·IQR].
    Відповідь: anomalies — список {label, value} у порядку ряду; label — значення колонки групування
    (наприклад дата чи місяць) або позиція в списку, якщо числа передано напряму.
    """
    try:
        labels, values = _load_series(values, result_id, DetectAnomaliesInput.MIN_VALUES)
    except ValueError as e:
        return _error(str(e))

    if method == "zscore":
        mean, std = _mean(values), _pstdev(values)
        if std == 0:  # усі значення однакові: розкиду немає — немає й викидів
            return _ok({"anomalies": []})
        anomalies = [
            {"label": label, "value": value}
            for label, value in zip(labels, values)
            if abs(value - mean) / std > Z_THRESHOLD
        ]
    else:
        q1, q3 = _quantile(values, 0.25), _quantile(values, 0.75)
        low, high = q1 - IQR_K * (q3 - q1), q3 + IQR_K * (q3 - q1)
        anomalies = [
            {"label": label, "value": value} for label, value in zip(labels, values) if value < low or value > high
        ]
    return _ok({"anomalies": anomalies})


@tool(args_schema=LinearForecastInput)
def linear_forecast(values: list[float] | None = None, result_id: str | None = None, periods_ahead: int = 3) -> str:
    """Побудова лінійного прогноза на вказану кількість періодів наперед.
    Джерело даних — щось одне:
    - result_id з відповіді run_query (запит з aggregation), згрупований за часом (month або date) — основний спосіб для даних з бази;
    - values — список чисел, лише коли чисел кілька.

    Кількість періодів для прогнозу periods_ahead. Якщо не вказати, по замовчуванню = 3

    Інструмент будує лінійний тренд (МНК), продовжений на periods_ahead періодів уперед.

    Повертає: forecast — список прогнозів; slope — середня зміна за період; intercept — значення прямої в точці 0.

    Що потрібно врахувати: пряма не враховує сезонність: сплески (наприклад, листопад) тягнуть прогноз угору
    """
    try:
        _, values = _load_series(values, result_id, LinearForecastInput.MIN_VALUES)
    except ValueError as e:
        return _error(str(e))

    n = len(values)
    mean_y = _mean(values)
    mean_x = (n - 1) / 2
    slope = sum((x - mean_x) * (y - mean_y) for x, y in enumerate(values)) / sum((x - mean_x) ** 2 for x in range(n))
    intercept = mean_y - slope * mean_x
    forecast = [round(intercept + slope * (n + k), 2) for k in range(periods_ahead)]

    return _ok({"forecast": forecast, "slope": round(slope, 2), "intercept": round(intercept, 2)})


@tool(args_schema=DeleteRecordsInput)
def delete_records(table: str, where_clause: str) -> str:
    """Видалення даних з бази.
    - where_clause — обов'язкова умова відбору даних для видалення. Виконання видалення без фільтрації заборонено.

    Справжнього видалення не відбувається, дані залишаються. 'Помітки на видалення' зберігаються в окремому файлі.
    При необхідності дію можливо відкотити.
    Дія потребує обов'язкового підтвердження користувача.

    Перед викликом перевір умову через run_query з COUNT(*) і назви людині, скільки рядків буде видалено.

    Повертає: deleted — скільки рядків позначено вперше, і where_clause.
    """
    sql_query = f"SELECT row_id FROM {table} WHERE {where_clause}"
    conn = db.connect()
    try:
        cursor = conn.execute(sql_query)
        row_ids = [row["row_id"] for row in cursor.fetchall()]
    except sqlite3.Error as e:
        return _error(f"Помилка SQL: {e}. Запит: {sql_query}")
    finally:
        conn.close()

    deleted = db.mark_deleted(row_ids, where_clause)

    return _ok({"deleted": deleted, "where_clause": where_clause})


# Помилки схем — тим самим конвертом, а не винятком. Новий інструмент — додай сюди.
for _tool in (run_query, describe_stats, detect_anomalies, linear_forecast, delete_records):
    _tool.handle_validation_error = _validation_error
