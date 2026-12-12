"""Що показати на екрані UI — без Streamlit.

Сторінка app.py лише малює. Що саме малювати, вирішують функції цього модуля зі стану графа ReAct,
тож їх перевіряє звичайний pytest (tests/test_ui_1_view.py), без браузера й без ключа.
"""

import json

from langchain_core.messages import AIMessage, HumanMessage, ToolMessage

from agent import REJECTED, preview_deletion


def _status(message: ToolMessage) -> str:
    """Статус з конверта {status, data/error}: "ok", "error" або "rejected"; усе, що не є конвертом, — "error".

    "rejected" — відмова користувача на паузі HITL: resume кладе в конверт помилку рівно agent.REJECTED.
    Для моделі це звичайна помилка, але на екрані це рішення людини, а не збій інструмента. Порівнюємо
    з тим самим REJECTED, а не з копією тексту, і строго: «Запит відхилено: ...» від інструмента — це "error".

    Наші інструменти повертають помилку конвертом, але виняток усередині інструмента ToolNode перетворює
    на звичайний текст ("Error: ..."), не JSON. Атрибут message.status тут не годиться: це статус виконання
    ("success", навіть коли в конверті "error").
    """
    try:
        envelope = json.loads(message.content)
        if envelope.get("error") == REJECTED:
            return "rejected"
        return envelope["status"]
    # AttributeError — JSON, але не словник (список, число): у нього немає .get
    except (json.JSONDecodeError, KeyError, TypeError, AttributeError):
        return "error"


def chat_items(messages: list) -> list[dict]:
    """Історія потоку ReAct у вигляді чату: на кожне питання людини — репліка user і репліка assistant.

    Репліка assistant збирається з усіх повідомлень ходу, до наступного HumanMessage:
    - tools — виклики з AIMessage.tool_calls по порядку; status — з ToolMessage з тим самим id
      або None, якщо результату ще немає (виклик чекає підтвердження людини);
    - text — content останньої AIMessage без викликів; "" — якщо відповіді ще немає (пауза).
    """
    # ToolMessage іде після свого AIMessage, тож статуси збираємо заздалегідь: tool_call_id → status
    statuses = {m.tool_call_id: _status(m) for m in messages if isinstance(m, ToolMessage)}

    items = []
    current = None  # репліка assistant поточного ходу; той самий об'єкт, що вже лежить в items
    for message in messages:
        if isinstance(message, HumanMessage):
            items.append({"role": "user", "text": message.content})
            current = None  # новий хід: наступна AIMessage почне нову репліку
        elif isinstance(message, AIMessage):
            if current is None:
                current = {"role": "assistant", "text": "", "tools": []}
                items.append(current)
            for call in message.tool_calls:
                current["tools"].append(
                    {
                        "name": call["name"],
                        "args": call["args"],
                        "status": statuses.get(call["id"]),
                    }
                )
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
