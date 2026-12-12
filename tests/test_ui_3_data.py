"""UI, крок 3: вкладки «Дані» й «База знань» — людина бачить, на чому працює агент, і може перевірити відповідь.

Що має бути в ui_view.py (тести знають лише це):
- data_rows() → list[dict] — усі рядки config.SALES_CSV, зокрема видалені:
  - колонки config.TABLES["sales"] (row_id з 1 за порядком у CSV, month = перші 7 символів date) і deleted;
  - quantity — int, unit_price і revenue — float: інакше таблиця сортує числа як текст, а суму не порахувати;
  - deleted — True для рядків з db.deleted_row_ids(): людина бачить, що агент позначив, а не лише що лишилося.
- filter_rows(rows, filters, show_deleted=False) → list[dict]:
  - filters — {колонка: [значення]}; рядок лишається, якщо значення кожної колонки є в її списку (І між колонками);
    порожній список або відсутня колонка — без фільтра;
  - show_deleted=False — видалені рядки сховані, як їх не бачить агент.
- summary(rows) → {"rows": кількість, "revenue": сума revenue}.
База знань — knowledge.load_documents(config.KNOWLEDGE_DIR), окрема функція не потрібна.

Сторінка app.py — три вкладки st.tabs: «Чат», «Дані», «База знань»:
- «Дані» — st.dataframe з відфільтрованими рядками й підсумок (кількість рядків, виручка);
- «База знань» — заголовок кожного документа (st.expander або st.markdown), текст — st.markdown.
"""

from pathlib import Path

import pytest
import streamlit as st
from fakes import FakeModel
from streamlit.testing.v1 import AppTest
from tool_helpers import FACTS

import agent
import config
import knowledge
from agent import build_graph
from tools import delete_records
from ui_view import data_rows, filter_rows, summary

APP = str(Path(__file__).resolve().parent.parent / "app.py")
JUNE = "2025-06"


def delete_test_orders() -> None:
    delete_records.invoke({"table": "sales", "where_clause": "customer = 'TEST'"})


# ============================== data_rows ==============================


class TestDataRows:
    def test_all_rows_of_the_csv(self):
        assert len(data_rows()) == FACTS["rows"]

    def test_columns_are_the_table_columns_and_deleted(self):
        assert set(data_rows()[0]) == set(config.TABLES["sales"]) | {"deleted"}

    def test_row_id_and_month_like_in_the_database(self):
        first, second = data_rows()[:2]
        assert (first["row_id"], second["row_id"]) == (1, 2)
        assert first["month"] == first["date"][:7]

    def test_numbers_are_numbers(self):
        row = data_rows()[0]
        assert isinstance(row["quantity"], int)
        assert isinstance(row["unit_price"], float)
        assert isinstance(row["revenue"], float)

    def test_nothing_is_deleted_at_first(self):
        assert not any(row["deleted"] for row in data_rows())

    def test_deleted_rows_stay_but_are_marked(self):
        """Видалення лише позначає рядки: у таблиці людина бачить, що саме позначив агент."""
        delete_test_orders()
        rows = data_rows()

        assert len(rows) == FACTS["rows"]
        deleted = [row for row in rows if row["deleted"]]
        assert len(deleted) == FACTS["data_errors"]["test_orders"]
        assert {row["customer"] for row in deleted} == {"TEST"}


# ============================== filter_rows / summary ==============================


class TestFilter:
    def test_no_filters_no_change(self):
        rows = data_rows()
        assert filter_rows(rows, {}) == rows

    def test_empty_list_is_no_filter(self):
        rows = data_rows()
        assert filter_rows(rows, {"region": []}) == rows

    def test_month_filter_gives_the_month_revenue(self):
        """Людина може сама перевірити число з відповіді агента: червень у таблиці — те саме, що в expected_facts."""
        june = filter_rows(data_rows(), {"month": [JUNE]})

        assert {row["month"] for row in june} == {JUNE}
        assert summary(june)["revenue"] == pytest.approx(FACTS["monthly_revenue_raw"][JUNE])

    def test_several_values_of_one_column(self):
        rows = filter_rows(data_rows(), {"region": ["Київ", "Львів"]})
        assert {row["region"] for row in rows} == {"Київ", "Львів"}

    def test_columns_combine_with_and(self):
        rows = filter_rows(data_rows(), {"region": ["Київ"], "category": ["ноутбуки"]})

        assert rows
        assert all(row["region"] == "Київ" and row["category"] == "ноутбуки" for row in rows)

    def test_deleted_rows_are_hidden_by_default(self):
        delete_test_orders()
        rows = filter_rows(data_rows(), {})

        assert len(rows) == FACTS["rows"] - FACTS["data_errors"]["test_orders"]
        assert not any(row["deleted"] for row in rows)

    def test_deleted_rows_on_request(self):
        delete_test_orders()
        assert len(filter_rows(data_rows(), {}, show_deleted=True)) == FACTS["rows"]


class TestSummary:
    def test_empty(self):
        assert summary([]) == {"rows": 0, "revenue": 0}

    def test_whole_year(self):
        total = summary(data_rows())
        assert total["rows"] == FACTS["rows"]
        assert total["revenue"] == pytest.approx(FACTS["total_revenue_raw"])


# ============================== Сторінка ==============================


@pytest.fixture
def page(monkeypatch) -> AppTest:
    model = FakeModel()
    monkeypatch.setattr(
        agent,
        "prepare_agent",
        lambda checkpointer=None, allow_writes=False: build_graph(model, checkpointer, allow_writes),
    )
    st.cache_resource.clear()
    return AppTest.from_file(APP, default_timeout=30).run()


def tab(at: AppTest, label_part: str):
    (found,) = [t for t in at.tabs if label_part in t.label]
    return found


class TestPage:
    def test_three_tabs(self, page):
        assert not page.exception
        labels = " ".join(t.label for t in page.tabs)
        assert "Чат" in labels and "Дані" in labels and "База знань" in labels

    def test_data_tab_shows_a_table(self, page):
        assert tab(page, "Дані").dataframe

    def test_data_tab_shows_the_total(self, page):
        """Без фільтрів підсумок — весь рік: 4002 рядки (у тексті можуть бути пробіли між розрядами)."""
        text = " ".join(md.value for md in tab(page, "Дані").markdown).replace(" ", "").replace(",", "")
        assert str(FACTS["rows"]) in text

    def test_total_reads_like_a_sentence(self, page):
        """Пробіли між розрядами ставляться лише в числах: спершу .replace(",", " ") з'їв кому у фразі
        й вийшло «4 002 рядків виручка ...»."""
        text = " ".join(md.value for md in tab(page, "Дані").markdown)
        assert "4 002 рядків**, виручка" in text

    def test_knowledge_tab_lists_every_document(self, page):
        knowledge_tab = tab(page, "База знань")
        shown = " ".join([e.label for e in knowledge_tab.expander] + [md.value for md in knowledge_tab.markdown])

        for document in knowledge.load_documents(config.KNOWLEDGE_DIR):
            assert document["title"] in shown
