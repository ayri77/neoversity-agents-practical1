"""Веб-сторінка агента-аналітика: чат з ReAct-агентом і підтвердження видалення (HITL).

Запуск: uv run --env-file .env streamlit run app.py — сторінка відкриється на http://localhost:8501.
Якщо задано змінну оточення APP_PASSWORD, сторінка спершу питає пароль (для публічного демо).

Як працює Streamlit: увесь цей файл виконується згори донизу заново на кожну дію людини — відкриття сторінки,
питання, клік по кнопці. Тож чат тут ніде не зберігається: на кожному прогоні він малюється зі стану потоку
в чекпойнтері (graph.get_state). Між прогонами живе лише st.session_state — у нас там тільки thread_id.

Що показувати, вирішує ui_view.py (chat_items, pending_calls); тут — лише малювання й кнопки.
"""

import hmac
import os
import re
import sqlite3
import uuid

import streamlit as st
from langgraph.checkpoint.sqlite import SqliteSaver

# саме import agent, а не from agent import ...: тест підміняє agent.prepare_agent підробленою моделлю,
# а from-імпорт запам'ятав би справжню функцію ще до підміни
import agent
import config
import db
import knowledge
from ui_view import chat_items, data_rows, filter_rows, pending_calls, summary

STATUS_ICONS = {"ok": "✅", "error": "❌", None: "⏸️", "rejected": "🚫"}

# ============================== Каркас ==============================


@st.cache_resource
def get_graph():
    """Граф ReAct з дозволеним видаленням і SqliteSaver — один на весь сервер.

    @st.cache_resource виконує функцію один раз і далі віддає той самий об'єкт: без нього кожен клік
    створював би нову модель і нове з'єднання з SQLite.
    check_same_thread=False: Streamlit обслуговує прогони сторінки в різних потоках.
    """
    config.RUNS_DIR.mkdir(exist_ok=True)
    conn = sqlite3.connect(config.AGENT_CHECKPOINT_PATH, check_same_thread=False)
    return agent.prepare_agent(SqliteSaver(conn), allow_writes=True)


def show_decision(decision: dict) -> None:
    """Що людина вирішила на паузі — кольоровим блоком у повідомленні агента.

    Блок паузи з кнопками після рішення зникає; без цього в чаті лишилася б лише відповідь моделі,
    і з неї не видно, що людину питали і що вона відповіла.
    """
    where = decision["args"].get("where_clause", "")
    asked = f"🗑️ Агент просив видалити рядки за умовою `{where}`"
    if decision["status"] == "rejected":
        st.info(f"{asked} — ви **відхилили**. Дані не змінено.")
    elif decision["status"] == "ok":
        st.success(f"{asked} — ви **підтвердили**. Позначено як видалені: **{decision['deleted']} рядків**.")
    else:
        st.error(f"{asked} — ви підтвердили, але видалення не виконано: {decision['error']}")


# колонки, за якими людина фільтрує таблицю, і їхні підписи
DATA_FILTERS = {"month": "Місяць", "region": "Регіон", "category": "Категорія", "channel": "Канал"}


def show_data() -> None:
    """Вкладка «Дані»: таблиця sales з фільтрами й підсумком — щоб звірити число з відповіді агента."""
    rows = data_rows()
    st.caption(
        "Ті самі рядки, що бачить агент. Видалені агентом рядки сховані — увімкніть «Показати видалені», "
        "щоб побачити, що саме позначено."
    )
    columns = st.columns(len(DATA_FILTERS))
    filters = {
        column: box.multiselect(label, sorted({row[column] for row in rows}), key=f"filter_{column}")
        for box, (column, label) in zip(columns, DATA_FILTERS.items())
    }
    show_deleted = st.checkbox("Показати видалені", key="show_deleted")

    shown = filter_rows(rows, filters, show_deleted)
    total = summary(shown)
    rows_text = f"{total['rows']:,}".replace(",", " ")  # пробіл між розрядами, як у відповідях агента
    revenue_text = f"{total['revenue']:,.0f}".replace(",", " ")  # 5 410 070
    st.markdown(f"**{rows_text} рядків**, виручка **{revenue_text} грн**")
    # row_id першим: за ним агент видаляє рядки, і його видно в умовах на паузі
    st.dataframe(shown, hide_index=True, width="stretch", column_order=[*config.TABLES["sales"], "deleted"])


def show_knowledge() -> None:
    """Вкладка «База знань»: документи, які агент знаходить через search_knowledge."""
    st.caption(
        "Інструкції, які агент шукає сам, коли вирішить, що вони потрібні: як перевіряти якість даних, "
        "пояснювати аномалії, будувати прогноз і що можна видаляти. Чисел про продажі тут немає."
    )
    for document in knowledge.load_documents(config.KNOWLEDGE_DIR):
        with st.expander(document["title"]):
            # «## Розділ» документа всередині блоку виглядав би більшим за сторінку: заголовки на два рівні нижче
            st.markdown(re.sub(r"^(#+) ", r"##\1 ", document["text"], flags=re.MULTILINE))


def new_thread_id() -> str:
    """Розмова на сторінці — окремий потік у чекпойнтері; префікс ui- відрізняє їх від потоків CLI."""
    return f"ui-{uuid.uuid4().hex[:8]}"


def password_ok() -> bool:
    """Чи можна показувати сторінку. Без APP_PASSWORD (локальний запуск) — завжди так.

    На Community Cloud секрет верхнього рівня з Secrets стає змінною оточення, на Render її задають
    у налаштуваннях сервісу — тож код один для обох. Правильний пароль запам'ятовується в st.session_state:
    інакше його питало б на кожен клік, бо кожен клік — новий прогін скрипта.
    """
    expected = os.environ.get("APP_PASSWORD")
    if not expected or st.session_state.get("authenticated"):
        return True
    entered = st.text_input("Пароль", type="password", key="password")
    if not entered:
        return False
    # compare_digest — порівняння за сталий час; рядки str він приймає лише ASCII, тому байти
    if hmac.compare_digest(entered.encode(), expected.encode()):
        st.session_state["authenticated"] = True
        st.rerun()  # перемалювати вже без поля пароля
    st.error("Неправильний пароль.")
    return False


st.set_page_config(page_title="Аналітик продажів", page_icon="📊")
st.title("📊 Аналітик продажів")
st.caption("Продажі магазину електроніки за 2025 рік. Видалення даних — лише після вашого підтвердження.")

# до пароля — ані чату, ані графа: модель не створюється й ключ OpenAI не витрачається
if not password_ok():
    st.stop()

# перше відкриття сторінки — нова розмова; далі той самий thread_id до кнопки «Нова розмова»
if "thread_id" not in st.session_state:
    st.session_state["thread_id"] = new_thread_id()

with st.sidebar:
    # кнопка повертає True лише в тому прогоні, який почався з кліку по ній;
    # новий thread_id одразу діє нижче в цьому ж прогоні — чат порожній
    if st.button("Нова розмова", key="new_chat"):
        st.session_state["thread_id"] = new_thread_id()
    st.caption(f"Розмова: {st.session_state['thread_id']}")

    # оверлей видалень один на сервер: на демо видалене одним відвідувачем побачать усі — тому скидання
    deleted = len(db.deleted_row_ids())
    if st.button(
        f"Скинути видалення ({deleted})",
        key="reset_deletions",
        disabled=not deleted,
        help="Повернути всі рядки, які агент позначив як видалені. Вихідні дані не змінювались.",
    ):
        db.clear_deletions()
        st.rerun()  # таблиця й лічильник — уже без позначок

graph = get_graph()
thread_config = {"configurable": {"thread_id": st.session_state["thread_id"]}}
snapshot = graph.get_state(thread_config)  # стан потоку з чекпойнтера: messages, next (пауза)

# вкладки — лише вигляд: весь скрипт усе одно виконується згори донизу, кожна вкладка малює своє
chat_tab, data_tab, knowledge_tab = st.tabs(["💬 Чат", "📋 Дані", "📚 База знань"])

with chat_tab:
    # ============================== Чат ==============================

    for item in chat_items(snapshot.values.get("messages", [])):
        if item["role"] == "user":
            with st.chat_message("user"):
                st.markdown(item["text"])
        else:
            with st.chat_message("assistant"):
                # рішення людини — першими: за часом запит на видалення й відповідь людини були до відповіді агента
                for decision in item["decisions"]:
                    show_decision(decision)
                if item["text"]:
                    st.markdown(item["text"])
                elif any(tool["status"] is None for tool in item["tools"]):
                    st.markdown("⏸️ Чекаю на ваше рішення щодо видалення — воно нижче.")
                if item["tools"]:
                    with st.expander(f"Інструменти ({len(item['tools'])})"):
                        for call in item["tools"]:
                            st.markdown(f"{STATUS_ICONS[call['status']]} {call['name']}")
                            st.json(call["args"], expanded=False)

    # ============================== Пауза перед видаленням ==============================

    pending = pending_calls(snapshot)

    if pending:
        st.warning("🗑️ Агент хоче змінити дані. Перевірте, що буде видалено, і підтвердіть або відхиліть.")

        for call in pending:
            st.markdown(f"`{call['name']}`")
            st.json(call["args"])

            preview = call["preview"]
            if preview is None:
                continue
            if "error" in preview:
                st.error(f"Умова з помилкою: {preview['error']}")
            else:
                st.markdown(f"Буде позначено: **{preview['rows']} рядків**, виручка **{preview['revenue']:,.0f} грн**")

        left, right = st.columns(2)
        decision = None
        if left.button("Підтвердити", key="approve", type="primary"):
            decision = True
        if right.button("Відхилити", key="reject"):
            decision = False

        if decision is not None:
            try:
                agent.resume(graph, thread_config, approved=decision)
            except Exception as e:  # noqa: BLE001
                st.error(f"Агент не відповів: {e}")
            else:
                st.rerun()

    # ============================== Питання ==============================

    # поки граф на паузі, нове питання не приймаємо: на виклик delete_records ще немає відповіді,
    # і нове HumanMessage після нього зламало б історію
    question = st.chat_input("Питання про продажі", disabled=bool(pending))
    if question:
        with st.spinner("Агент працює…"):
            try:
                agent.run_agent(graph, question, thread_config)
            # будь-яка помилка: мережа, ключ, тайм-аут OpenAI — сторінка не падає, людина бачить причину
            except Exception as e:  # noqa: BLE001
                st.error(f"Агент не відповів: {e}")
            else:
                # перемалювати сторінку з новим станом потоку: відповідь або пауза
                st.rerun()

with data_tab:
    show_data()

with knowledge_tab:
    show_knowledge()
