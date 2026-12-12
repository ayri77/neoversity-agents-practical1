"""Дані продажів як SQLite-база в пам'яті, лише для читання.

Кожен connect() будує базу заново з CSV: 4000 рядків завантажуються за мілісекунди, зате
стан між викликами ніде не накопичується. Рядки, позначені в оверлеї видалень, у базу не потрапляють.
"""

import csv
import json
import sqlite3
from datetime import datetime

import config

_COLUMN_TYPES = {
    "row_id": "INTEGER",
    "quantity": "INTEGER",
    "unit_price": "REAL",
    "revenue": "REAL",
}


def deleted_row_ids() -> set[int]:
    """row_id рядків, які вже позначені як видалені."""
    path = config.DELETIONS_PATH
    if not path.exists():
        return set()
    entries = json.loads(path.read_text(encoding="utf-8"))
    return {entry["row_id"] for entry in entries}


def mark_deleted(row_ids: list[int], where_clause: str) -> int:
    """Позначає рядки як видалені в оверлеї. Повертає, скільки рядків позначено вперше.

    Вихідний CSV не змінюється: «видалення» — це запис в окремому файлі, який можна переглянути
    або відкотити, просто видаливши запис.
    """
    path = config.DELETIONS_PATH
    entries = json.loads(path.read_text(encoding="utf-8")) if path.exists() else []
    already = {entry["row_id"] for entry in entries}
    now = datetime.now().isoformat(timespec="seconds")
    new = [{"row_id": rid, "deleted_at": now, "where_clause": where_clause} for rid in row_ids if rid not in already]
    if new:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(entries + new, ensure_ascii=False, indent=2), encoding="utf-8")
    return len(new)


def clear_deletions() -> int:
    """Знімає всі позначки видалення: агент знову бачить усі рядки. Повертає, скільки рядків було позначено.

    Для публічного демо: оверлей один на сервер, і видалене одним відвідувачем бачили б усі наступні.
    Вихідний CSV не змінювався, тож нічого не втрачається.
    """
    path = config.DELETIONS_PATH
    if not path.exists():
        return 0
    cleared = len(deleted_row_ids())
    path.unlink()
    return cleared


def connect() -> sqlite3.Connection:
    """Нове з'єднання: таблиця sales без видалених рядків, запис заборонено (PRAGMA query_only)."""
    columns = config.TABLES["sales"]
    conn = sqlite3.connect(":memory:")
    conn.row_factory = sqlite3.Row
    column_defs = ", ".join(f"{name} {_COLUMN_TYPES.get(name, 'TEXT')}" for name in columns)
    conn.execute(f"CREATE TABLE sales ({column_defs})")

    deleted = deleted_row_ids()
    with config.SALES_CSV.open(encoding="utf-8", newline="") as f:
        rows = [
            {**row, "row_id": row_id, "month": row["date"][:7]}
            for row_id, row in enumerate(csv.DictReader(f), start=1)
            if row_id not in deleted
        ]
    placeholders = ", ".join("?" for _ in columns)
    conn.executemany(
        f"INSERT INTO sales ({', '.join(columns)}) VALUES ({placeholders})",
        ([row[name] for name in columns] for row in rows),
    )
    conn.commit()
    # Третій шар захисту: навіть якщо небезпечний where_clause пройде перевірки схеми,
    # база відмовить у будь-якому записі.
    conn.execute("PRAGMA query_only = ON")
    return conn
