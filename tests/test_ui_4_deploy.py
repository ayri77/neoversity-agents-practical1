"""UI, крок 4: публічне демо — пароль на вході й скидання видалень.

На Streamlit Community Cloud сторінку відкриває будь-хто з посиланням, а кожне питання витрачає ключ OpenAI.
Видалення там спільні для всіх відвідувачів: оверлей runs/deletions.json один на сервер.

Що має бути (тести знають лише це):
- пароль — змінна оточення APP_PASSWORD. На Community Cloud секрет верхнього рівня з Secrets стає змінною
  оточення, на Render її задають у налаштуваннях сервісу; локально її немає — і пароль не питається;
  - поки пароль не введено: st.text_input(key="password"), більше нічого — ні вкладок, ні чату, і граф
    (а з ним модель) не створюється;
  - неправильний пароль — st.error; правильний — сторінка відкривається й лишається відкритою до кінця сесії
    (st.session_state), без повторного введення на кожен клік;
  - порівняння — hmac.compare_digest по байтах: для str він приймає лише ASCII, і пароль кирилицею впав би;
- db.clear_deletions() → скільки рядків було позначено; після нього db.deleted_row_ids() порожній;
- кнопка key="reset_deletions" у st.sidebar знімає всі позначки; коли знімати нічого — вимкнена (disabled).
"""

from pathlib import Path

import pytest
import streamlit as st
from fakes import FakeModel
from streamlit.testing.v1 import AppTest
from tool_helpers import FACTS

import agent
import db
from agent import build_graph
from tools import delete_records

APP = str(Path(__file__).resolve().parent.parent / "app.py")
PASSWORD = "демо-2026"  # кирилиця навмисно: так перевіряємо й порівняння не-ASCII
TEST_ORDERS = FACTS["data_errors"]["test_orders"]


def delete_test_orders() -> None:
    delete_records.invoke({"table": "sales", "where_clause": "customer = 'TEST'"})


@pytest.fixture
def graph_builds(monkeypatch) -> list:
    """Підроблена модель; список рахує, скільки разів сторінка будувала граф."""
    built = []

    def prepare(checkpointer=None, allow_writes=False):
        built.append(1)
        return build_graph(FakeModel(), checkpointer, allow_writes)

    monkeypatch.setattr(agent, "prepare_agent", prepare)
    st.cache_resource.clear()
    return built


def open_page() -> AppTest:
    return AppTest.from_file(APP, default_timeout=30).run()


def is_open(at: AppTest) -> bool:
    return bool(at.tabs) and bool(at.chat_input)


# ============================== Пароль ==============================


class TestNoPasswordConfigured:
    def test_opens_right_away(self, monkeypatch, graph_builds):
        """Локально APP_PASSWORD немає: сторінка відкривається, як і раніше."""
        monkeypatch.delenv("APP_PASSWORD", raising=False)
        at = open_page()

        assert not at.exception
        assert is_open(at)
        assert not [t for t in at.text_input if t.key == "password"]


class TestPassword:
    @pytest.fixture(autouse=True)
    def password(self, monkeypatch):
        monkeypatch.setenv("APP_PASSWORD", PASSWORD)

    def test_asks_for_the_password_and_nothing_else(self, graph_builds):
        at = open_page()

        assert not at.exception
        assert at.text_input(key="password")
        assert not is_open(at)

    def test_no_model_before_the_password(self, graph_builds):
        """Без пароля граф не будується: модель і ключ не чіпаються взагалі."""
        open_page()
        assert graph_builds == []

    def test_wrong_password_is_refused(self, graph_builds):
        at = open_page()
        at.text_input(key="password").input("не той").run()

        assert not at.exception
        assert at.error
        assert not is_open(at)

    def test_right_password_opens_the_page(self, graph_builds):
        at = open_page()
        at.text_input(key="password").input(PASSWORD).run()

        assert not at.exception
        assert is_open(at)

    def test_stays_open_for_the_session(self, graph_builds):
        """Пароль вводять раз: наступні прогони сторінки (кожен клік) його не питають."""
        at = open_page()
        at.text_input(key="password").input(PASSWORD).run()
        at.run()

        assert is_open(at)
        assert not [t for t in at.text_input if t.key == "password"]


# ============================== Скидання видалень ==============================


class TestClearDeletions:
    def test_clears_and_counts(self):
        delete_test_orders()

        assert db.clear_deletions() == TEST_ORDERS
        assert db.deleted_row_ids() == set()

    def test_nothing_to_clear(self):
        assert db.clear_deletions() == 0
        assert db.deleted_row_ids() == set()

    def test_rows_are_back_in_the_database(self):
        """Після скидання агент знову бачить усі рядки."""
        delete_test_orders()
        db.clear_deletions()

        count = db.connect().execute("SELECT COUNT(*) FROM sales").fetchone()[0]
        assert count == FACTS["rows"]


class TestResetButton:
    @pytest.fixture(autouse=True)
    def no_password(self, monkeypatch):
        monkeypatch.delenv("APP_PASSWORD", raising=False)

    def test_disabled_when_nothing_is_deleted(self, graph_builds):
        at = open_page()
        assert at.button(key="reset_deletions").disabled

    def test_clears_what_the_agent_deleted(self, graph_builds):
        delete_test_orders()
        at = open_page()

        assert not at.button(key="reset_deletions").disabled
        at.button(key="reset_deletions").click().run()

        assert not at.exception
        assert db.deleted_row_ids() == set()
        assert at.button(key="reset_deletions").disabled
