"""Сховище результатів run_query: повний результат лежить у файлі, моделі віддається лише result_id.

Файл, а не словник у пам'яті: після відновлення агента з чекпойнта (SqliteSaver) у його стані
залишаться посилання на result_id, і вони мають працювати й у новому процесі.
"""

import json
import re
import uuid

import config

RESULT_ID_PATTERN = re.compile(r"^r_[0-9a-f]{8}$")


def save(query: str, columns: list[str], rows: list[dict], value_column: str | None) -> str:
    """Зберігає результат запиту і повертає його result_id.

    value_column — назва стовпця з числами для аналізу ('value' у агрегованому запиті)
    або None, якщо запит не агрегований і аналізувати його напряму не можна.
    """
    result_id = f"r_{uuid.uuid4().hex[:8]}"
    config.RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    payload = {"query": query, "columns": columns, "rows": rows, "value_column": value_column}
    (config.RESULTS_DIR / f"{result_id}.json").write_text(json.dumps(payload, ensure_ascii=False), encoding="utf-8")
    return result_id


def load(result_id: str) -> dict:
    """Збережений результат: ключі query, columns, rows, value_column.

    ValueError — якщо формат id неправильний (захист від шляхів на кшталт '../'),
    KeyError — якщо такого результату немає.
    """
    if not RESULT_ID_PATTERN.match(result_id):
        raise ValueError(f"Неправильний result_id: {result_id!r}, очікується формат r_xxxxxxxx")
    path = config.RESULTS_DIR / f"{result_id}.json"
    if not path.exists():
        raise KeyError(f"Результату {result_id} немає: спершу виконай run_query")
    return json.loads(path.read_text(encoding="utf-8"))
