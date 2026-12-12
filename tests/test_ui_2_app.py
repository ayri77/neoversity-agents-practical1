"""UI, крок 2: сторінка app.py (Streamlit) — чат з ReAct-агентом і підтвердження видалення.

AppTest запускає app.py в пам'яті, без браузера: «вводить» питання, «натискає» кнопки й дає прочитати, що
намальовано. Модель — FakeModel: тест підміняє agent.prepare_agent, тож ключ і мережа не потрібні.

Що має бути в app.py (тести знають лише це):
- граф — agent.prepare_agent(<SqliteSaver на config.AGENT_CHECKPOINT_PATH>, allow_writes=True), викликаний саме
  як agent.prepare_agent (не from agent import ...: інакше тест не підмінить модель) і закешований
  @st.cache_resource — один на сервер, а не новий на кожен клік;
- st.session_state["thread_id"] — створюється при першому відкритті, починається з "ui-";
- чат — st.chat_message("user") / st.chat_message("assistant") на кожен елемент chat_items(...) зі стану потоку;
  текст і назви інструментів — через st.markdown (інструменти можна сховати в st.expander);
- питання — st.chat_input; після прогону агента сторінка перемальовується й показує відповідь;
- пауза (pending_calls не порожній): st.warning; для delete_records — текст з "<rows> рядків";
  кнопки з key="approve" і key="reject" викликають agent.resume(...); поле питання вимкнене (disabled);
- відхилений виклик (status "rejected") позначений у повідомленні assistant значком 🚫;
- рішення людини (decisions з chat_items) — у тому самому повідомленні assistant, будь-яким st.* з текстом
  (markdown, info, success, error, warning): при відмові — слово «відхил…», при підтвердженні — «підтвердж…»
  і скільки рядків позначено;
- кнопка key="new_chat" (у st.sidebar) — новий thread_id, порожній чат;
- помилка агента (мережа, ключ) — st.error, а не падіння сторінки.
"""

from pathlib import Path

import pytest
import streamlit as st
from fakes import FakeModel, answer, count_query, tool_call
from streamlit.testing.v1 import AppTest

import agent
import db
from agent import build_graph

APP = str(Path(__file__).resolve().parent.parent / "app.py")
COUNT_QUESTION = "Скільки рядків у таблиці sales?"
DELETE_QUESTION = "Видали тестові замовлення"
TEST_CONDITION = "customer = 'TEST'"


class BrokenModel:
    """Модель, до якої не достукатися: так виглядає збій мережі або неправильний ключ."""

    def invoke(self, request: list):
        raise RuntimeError("немає з'єднання з OpenAI")


def open_app(monkeypatch, model) -> AppTest:
    """app.py з підробленою моделлю, після першого відкриття сторінки."""
    monkeypatch.setattr(
        agent,
        "prepare_agent",
        lambda checkpointer=None, allow_writes=False: build_graph(model, checkpointer, allow_writes),
    )
    # кеш @st.cache_resource живе весь процес: без очищення тест отримав би граф попереднього тесту
    st.cache_resource.clear()
    return AppTest.from_file(APP, default_timeout=30).run()


def ask(at: AppTest, question: str) -> AppTest:
    return at.chat_input[0].set_value(question).run()


def messages(at: AppTest) -> list[tuple[str, list[str]]]:
    """Чат як (роль, усі markdown-тексти всередині повідомлення, разом з expander)."""
    return [(m.name, [md.value for md in m.markdown]) for m in at.chat_message]


def bubble_text(at: AppTest, index: int) -> str:
    """Увесь текст одного повідомлення чату: markdown і кольорові блоки (info, success, warning, error)."""
    bubble = at.chat_message[index]
    parts = [
        element.value
        for kind in ("markdown", "info", "success", "warning", "error")
        for element in getattr(bubble, kind)
    ]
    return "\n".join(parts)


def page_text(at: AppTest) -> str:
    return "\n".join(md.value for md in at.markdown)


def delete_call() -> object:
    return tool_call("delete_records", "d1", table="sales", where_clause=TEST_CONDITION)


@pytest.fixture
def paused_app(monkeypatch):
    """Сторінка на паузі: агент попросив видалити тестові замовлення."""
    at = open_app(monkeypatch, FakeModel(delete_call(), answer("Готово.")))
    return ask(at, DELETE_QUESTION)


# ============================== Відкриття ==============================


class TestOpen:
    def test_opens_without_errors(self, monkeypatch):
        at = open_app(monkeypatch, FakeModel())

        assert not at.exception
        assert len(at.chat_input) == 1

    def test_starts_with_an_empty_chat(self, monkeypatch):
        at = open_app(monkeypatch, FakeModel())

        assert messages(at) == []

    def test_conversation_gets_a_thread(self, monkeypatch):
        at = open_app(monkeypatch, FakeModel())

        assert at.session_state["thread_id"].startswith("ui-")


# ============================== Чат ==============================


class TestChat:
    def test_question_and_answer(self, monkeypatch):
        at = ask(open_app(monkeypatch, FakeModel(count_query("c1"), answer("4002 рядки."))), COUNT_QUESTION)

        assert not at.exception
        (user_role, user_texts), (bot_role, bot_texts) = messages(at)
        assert (user_role, user_texts) == ("user", [COUNT_QUESTION])
        assert bot_role == "assistant"
        assert "4002 рядки." in bot_texts

    def test_tools_are_listed_under_the_answer(self, monkeypatch):
        """Ментор бачить не лише відповідь, а й чим агент до неї дійшов."""
        at = ask(open_app(monkeypatch, FakeModel(count_query("c1"), answer("4002 рядки."))), COUNT_QUESTION)

        bot_texts = messages(at)[1][1]
        assert any("run_query" in text for text in bot_texts)

    def test_second_question_continues_the_conversation(self, monkeypatch):
        model = FakeModel(count_query("c1"), answer("4002 рядки."), answer("Будь ласка."))
        at = ask(ask(open_app(monkeypatch, model), COUNT_QUESTION), "Дякую!")

        assert [role for role, _ in messages(at)] == ["user", "assistant", "user", "assistant"]
        assert "Будь ласка." in messages(at)[3][1]

    def test_history_is_read_from_the_checkpointer(self, monkeypatch):
        """Чат малюється зі стану потоку в SqliteSaver: після перезапуску сервера розмова на місці."""
        at = ask(open_app(monkeypatch, FakeModel(count_query("c1"), answer("4002 рядки."))), COUNT_QUESTION)
        thread_id = at.session_state["thread_id"]

        # «перезапуск»: новий граф, нова модель, яку ніхто не викликає; той самий потік
        st.cache_resource.clear()
        restarted = AppTest.from_file(APP, default_timeout=30)
        restarted.session_state["thread_id"] = thread_id
        restarted.run()

        assert not restarted.exception
        assert "4002 рядки." in messages(restarted)[1][1]

    def test_new_chat_starts_a_new_thread(self, monkeypatch):
        at = ask(open_app(monkeypatch, FakeModel(count_query("c1"), answer("4002 рядки."))), COUNT_QUESTION)
        old_thread = at.session_state["thread_id"]

        at.button(key="new_chat").click().run()

        assert at.session_state["thread_id"] != old_thread
        assert messages(at) == []

    def test_agent_error_is_shown_not_raised(self, monkeypatch):
        at = ask(open_app(monkeypatch, BrokenModel()), COUNT_QUESTION)

        assert not at.exception
        assert at.error, "людина має побачити, що агент не відповів"


# ============================== Пауза перед видаленням ==============================


class TestPause:
    def test_pause_is_announced(self, paused_app):
        assert not paused_app.exception
        assert paused_app.warning

    def test_preview_shows_how_many_rows(self, paused_app):
        """Людина підтверджує підсумок, порахований кодом, а не умову, яку важко прочитати."""
        assert "20 рядків" in page_text(paused_app)

    def test_both_buttons_are_offered(self, paused_app):
        keys = {button.key for button in paused_app.button}
        assert {"approve", "reject"} <= keys

    def test_no_new_question_while_paused(self, paused_app):
        """Нове питання в потік на паузі зламало б історію: на виклик delete_records немає відповіді."""
        assert paused_app.chat_input[0].proto.disabled

    def test_nothing_is_deleted_before_the_decision(self, paused_app):
        assert db.deleted_row_ids() == set()


class TestDecision:
    def test_approve_deletes_and_continues(self, paused_app):
        at = paused_app.button(key="approve").click().run()

        assert not at.exception
        assert len(db.deleted_row_ids()) == 20
        assert "Готово." in messages(at)[-1][1]

    def test_reject_keeps_the_data_and_continues(self, paused_app):
        at = paused_app.button(key="reject").click().run()

        assert not at.exception
        assert db.deleted_row_ids() == set()
        assert "Готово." in messages(at)[-1][1]

    def test_rejection_is_marked_in_the_chat(self, paused_app):
        """Що видалення відхилила людина, видно на сторінці, а не лише зі слів моделі."""
        at = paused_app.button(key="reject").click().run()

        assert any("🚫" in text for text in messages(at)[-1][1])

    def test_rejection_mark_survives_a_page_reload(self, paused_app):
        """Позначка береться зі стану потоку, а не з кліку: після нового прогону сторінки вона на місці."""
        at = paused_app.button(key="reject").click().run()
        at.run()

        assert any("🚫" in text for text in messages(at)[-1][1])

    def test_rejection_is_told_in_the_answer_bubble(self, paused_app):
        """Блок паузи після рішення зникає — у чаті має лишитися, що людину питали і що вона відхилила."""
        at = paused_app.button(key="reject").click().run()

        assert "відхил" in bubble_text(at, -1).lower()

    def test_approval_is_told_with_the_row_count(self, paused_app):
        at = paused_app.button(key="approve").click().run()

        text = bubble_text(at, -1).lower()
        assert "підтверд" in text
        assert "20" in text

    def test_decision_is_still_told_after_a_reload(self, paused_app):
        at = paused_app.button(key="reject").click().run()
        at.run()

        assert "відхил" in bubble_text(at, -1).lower()

    def test_buttons_disappear_after_the_decision(self, paused_app):
        at = paused_app.button(key="approve").click().run()

        keys = {button.key for button in at.button}
        assert not {"approve", "reject"} & keys
        assert not at.chat_input[0].proto.disabled
