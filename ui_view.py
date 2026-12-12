"""Що показати на екрані UI — без Streamlit.

Сторінка app.py лише малює. Що саме малювати, вирішують функції цього модуля: чат і паузу — зі стану графа
ReAct, таблицю даних — з CSV і оверлею видалень. Тож їх перевіряє звичайний pytest (tests/test_ui_1_view.py,
tests/test_ui_3_data.py), без браузера й без ключа.
"""

import csv
import json

from langchain_core.messages import AIMessage, HumanMessage, ToolMessage

import config
import db
from agent import REJECTED, WRITE_TOOL_NAMES, preview_deletion


def _envelope(message: ToolMessage) -> dict:
    """Конверт {status, data/error} з ToolMessage; усе, що не є конвертом, — конверт з помилкою.

    Наші інструменти повертають помилку конвертом, але виняток усередині інструмента ToolNode перетворює
    на звичайний текст ("Error: ..."), не JSON.
    """
    try:
        envelope = json.loads(message.content)
    except (json.JSONDecodeError, TypeError):
        return {"status": "error", "error": str(message.content)}
    # JSON, але не конверт (список, число, словник без status) — теж помилка, текст як є
    if not isinstance(envelope, dict) or "status" not in envelope:
        return {"status": "error", "error": str(message.content)}
    return envelope


def _status(envelope: dict) -> str:
    """Статус для екрана: "ok", "error" або "rejected".

    "rejected" — відмова користувача на паузі HITL: resume кладе в конверт помилку рівно agent.REJECTED.
    Для моделі це звичайна помилка, але на екрані це рішення людини, а не збій інструмента. Порівнюємо
    з тим самим REJECTED, а не з копією тексту, і строго: «Запит відхилено: ...» від інструмента — це "error".
    Атрибут ToolMessage.status тут не годиться: це статус виконання ("success", навіть коли в конверті "error").
    """
    if envelope.get("error") == REJECTED:
        return "rejected"
    return envelope["status"]


def _decision(call: dict, envelope: dict) -> dict:
    """Рішення людини щодо виклику, який змінює дані: що вирішила і чим скінчилося."""
    status = _status(envelope)
    return {
        "name": call["name"],
        "args": call["args"],
        "status": status,
        "deleted": envelope.get("data", {}).get("deleted") if status == "ok" else None,
        "error": envelope.get("error") if status == "error" else None,
    }


def chat_items(messages: list) -> list[dict]:
    """Історія потоку ReAct у вигляді чату: на кожне питання людини — репліка user і репліка assistant.

    Репліка assistant збирається з усіх повідомлень ходу, до наступного HumanMessage:
    - tools — виклики з AIMessage.tool_calls по порядку; status — з ToolMessage з тим самим id
      або None, якщо результату ще немає (виклик чекає підтвердження людини);
    - text — content останньої AIMessage без викликів; "" — якщо відповіді ще немає (пауза);
    - decisions — що людина вирішила щодо викликів, які змінюють дані (_decision). Блок паузи після
      рішення зникає, тож лише так у чаті лишається, що людину питали і що вона відповіла. Виклик, який
      ще чекає рішення, сюди не потрапляє: його показує pending_calls.
    """
    # ToolMessage іде після свого AIMessage, тож конверти збираємо заздалегідь: tool_call_id → конверт
    envelopes = {m.tool_call_id: _envelope(m) for m in messages if isinstance(m, ToolMessage)}

    items = []
    current = None  # репліка assistant поточного ходу; той самий об'єкт, що вже лежить в items
    for message in messages:
        if isinstance(message, HumanMessage):
            items.append({"role": "user", "text": message.content})
            current = None  # новий хід: наступна AIMessage почне нову репліку
        elif isinstance(message, AIMessage):
            if current is None:
                current = {"role": "assistant", "text": "", "tools": [], "decisions": []}
                items.append(current)
            for call in message.tool_calls:
                envelope = envelopes.get(call["id"])  # None — результату ще немає (пауза)
                current["tools"].append(
                    {
                        "name": call["name"],
                        "args": call["args"],
                        "status": _status(envelope) if envelope else None,
                    }
                )
                if envelope and call["name"] in WRITE_TOOL_NAMES:
                    current["decisions"].append(_decision(call, envelope))
            # відповідь без викликів — текст для людини; повідомлення guard про зупинку теж таке
            if not message.tool_calls:
                current["text"] = message.content

    return items


def pending_calls(snapshot) -> list[dict]:
    """Що людина підтверджує на паузі: кожен виклик останньої відповіді моделі.

    snapshot — graph.get_state(config). Паузи немає — порожній список.
    Для delete_records preview — що буде позначено (рядки й виручка), порахований кодом за тією самою
    умовою; для інших інструментів — None.
    """
    if snapshot.next != ("write_tools",):
        return []

    items = []
    for call in snapshot.values["messages"][-1].tool_calls:
        preview = None
        if call["name"] == "delete_records":
            table = call["args"].get("table")
            where_clause = call["args"].get("where_clause")
            # аргументи пише модель, і схема перевіряє їх лише під час виконання — тобто вже після паузи
            if table and where_clause:
                preview = preview_deletion(table, where_clause)
            else:
                preview = {"error": "у виклику немає table або where_clause"}
        items.append({"name": call["name"], "args": call["args"], "preview": preview})

    return items


# ============================== Дані ==============================

# з CSV усе приходить текстом; без перетворення таблиця сортувала б 900 після 10000, а суму не порахувати
_NUMBER_TYPES = {"quantity": int, "unit_price": float, "revenue": float}


def data_rows() -> list[dict]:
    """Усі рядки CSV, зокрема видалені, — з тими самими row_id і month, що бачить агент у базі.

    deleted — чи позначив рядок delete_records (оверлей runs/deletions.json). Видалені не ховаємо тут:
    людина має бачити, що саме позначив агент, а не лише що лишилося. Ховає їх filter_rows.
    """
    deleted = db.deleted_row_ids()
    rows = []
    with config.SALES_CSV.open(encoding="utf-8", newline="") as f:
        for row_id, row in enumerate(csv.DictReader(f), start=1):
            for column, to_number in _NUMBER_TYPES.items():
                row[column] = to_number(row[column])
            rows.append({**row, "row_id": row_id, "month": row["date"][:7], "deleted": row_id in deleted})
    return rows


def filter_rows(rows: list[dict], filters: dict[str, list], show_deleted: bool = False) -> list[dict]:
    """Рядки, що проходять усі фільтри: {колонка: [дозволені значення]}; порожній список — без фільтра.

    Між колонками — І (Київ і ноутбуки), всередині однієї — АБО (Київ або Львів), як у мультивиборі.
    Видалені рядки за замовчуванням сховані: так дані бачить агент.
    """
    active = {column: set(values) for column, values in filters.items() if values}
    return [
        row
        for row in rows
        if (show_deleted or not row["deleted"]) and all(row[column] in values for column, values in active.items())
    ]


def summary(rows: list[dict]) -> dict:
    """Підсумок під таблицею: скільки рядків і яка виручка — щоб звірити з відповіддю агента."""
    return {"rows": len(rows), "revenue": sum(row["revenue"] for row in rows)}
