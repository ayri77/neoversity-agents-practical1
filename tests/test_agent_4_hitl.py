"""Крок 5а: людина підтверджує видалення (HITL) — interrupt_before перед вузлом write_tools.

Що має бути в agent.py (тести знають лише це):
- WRITE_TOOLS = [delete_records] — інструменти, що змінюють дані.
- build_graph(llm, checkpointer=None, allow_writes=False):
  - allow_writes=False (як зараз; так граф будує і P&E): delete_records моделі недоступний;
  - allow_writes=True — три окремі речі:
    1) вузол write_tools: ToolNode з LLM_TOOLS + WRITE_TOOLS;
    2) route (на кожному кроці прогону) веде у write_tools, якщо в останній відповіді моделі є хоча б
       один виклик delete_records, інакше — у tools, як зараз;
    3) compile(..., interrupt_before=["write_tools"]) — правило на весь час життя графа: щоразу, коли
       прогін доходить до write_tools, граф зберігає стан і зупиняється перед ним.
    Пауза — це збережений стан, тож без checkpointer → ValueError.
- run_agent(graph, question, thread_config=None) — те саме, що зараз, а thread_config передається в invoke.
- resume(graph, thread_config, approved) → стан після продовження:
  - approved=True — просто продовжити: graph.invoke(None, thread_config), write_tools виконається;
  - approved=False — спершу update_state(..., as_node="write_tools") з ToolMessage на КОЖЕН tool_call
    останньої відповіді (конверт {"status": "error", "error": "...відхилено..."}), потім продовжити;
  - паузи немає (get_state(...).next != ("write_tools",)) → ValueError.

Модель — FakeModel, checkpointer — InMemorySaver (у тесті на перезапуск — SqliteSaver на файлі).
"""

import csv
import json
import sqlite3

import pytest
from fakes import FakeModel, answer, count_query, tool_call
from langchain_core.messages import AIMessage, ToolMessage
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.checkpoint.sqlite import SqliteSaver
from tool_helpers import FACTS, ok

import config
import db
from agent import REJECTED, WRITE_TOOLS, build_graph, preview_deletion, resume, run_agent
from tools import delete_records

QUESTION = "Видали тестові замовлення"
TEST_ORDERS = FACTS["data_errors"]["test_orders"]


def thread(thread_id: str = "t1") -> dict:
    return {"configurable": {"thread_id": thread_id}}


def delete_test_orders(call_id: str = "d1") -> AIMessage:
    return tool_call("delete_records", call_id, table="sales", where_clause="customer = 'TEST'")


def paused_graph(model: FakeModel, checkpointer=None):
    """Граф з дозволеним видаленням, доведений до паузи: модель перевірила кількість і попросила видалити."""
    graph = build_graph(model, checkpointer=checkpointer or InMemorySaver(), allow_writes=True)
    run_agent(graph, QUESTION, thread())
    return graph


def tool_messages(request: list) -> list[ToolMessage]:
    return [m for m in request if isinstance(m, ToolMessage)]


# ============================== Будова графа ==============================


class TestBuild:
    def test_write_tools_are_delete_records(self):
        assert WRITE_TOOLS == [delete_records]

    def test_writes_need_a_checkpointer(self):
        """Пауза — це стан, збережений у чекпойнті. Без нього продовжити нема з чого."""
        with pytest.raises(ValueError):
            build_graph(FakeModel(), allow_writes=True)

    def test_without_writes_delete_is_not_available(self):
        """Граф за замовчуванням (так його будує P&E) видаляти не може: виклик не виконається."""
        model = FakeModel(delete_test_orders(), answer("Не вийшло."))
        run_agent(build_graph(model), QUESTION)

        assert db.deleted_row_ids() == set()
        assert model.calls == 2


# ============================== Пауза ==============================


class TestPause:
    def test_pauses_before_delete(self):
        model = FakeModel(count_query("c1", "customer = 'TEST'"), delete_test_orders())
        graph = paused_graph(model)

        snapshot = graph.get_state(thread())
        assert snapshot.next == ("write_tools",)
        assert db.deleted_row_ids() == set(), "до відповіді людини нічого не позначено"
        assert model.calls == 2

    def test_human_sees_what_will_be_deleted(self):
        """Людина рішає за станом паузи: який інструмент і з якою умовою."""
        graph = paused_graph(FakeModel(delete_test_orders()))

        call = graph.get_state(thread()).values["messages"][-1].tool_calls[0]
        assert call["name"] == "delete_records"
        assert call["args"]["where_clause"] == "customer = 'TEST'"

    def test_read_tools_do_not_pause(self):
        """Пауза лише перед видаленням: run_query виконується одразу."""
        model = FakeModel(count_query("c1"), answer("4002 рядки."))
        graph = build_graph(model, checkpointer=InMemorySaver(), allow_writes=True)
        result = run_agent(graph, "Скільки рядків?", thread())

        assert graph.get_state(thread()).next == ()
        assert result["messages"][-1].content == "4002 рядки."

    def test_delete_among_other_calls_pauses_too(self):
        """Модель може в одній відповіді і рахувати, і видаляти — тоді на паузу стає вся відповідь."""
        both = AIMessage(
            content="",
            tool_calls=[
                count_query("c1", "customer = 'TEST'").tool_calls[0],
                delete_test_orders("d1").tool_calls[0],
            ],
        )
        graph = paused_graph(FakeModel(both))

        assert graph.get_state(thread()).next == ("write_tools",)


# ============================== approve ==============================


class TestApprove:
    def test_approve_deletes_and_model_sees_the_count(self):
        model = FakeModel(delete_test_orders(), answer("Видалено 20 рядків."))
        graph = paused_graph(model)
        result = resume(graph, thread(), approved=True)

        assert len(db.deleted_row_ids()) == TEST_ORDERS
        [observation] = tool_messages(model.requests[1])
        assert json.loads(observation.content)["data"]["deleted"] == TEST_ORDERS
        assert result["messages"][-1].content == "Видалено 20 рядків."
        assert graph.get_state(thread()).next == ()


# ============================== reject ==============================


class TestReject:
    def test_reject_leaves_data_untouched(self):
        model = FakeModel(delete_test_orders(), answer("Добре, нічого не видаляю."))
        graph = paused_graph(model)
        result = resume(graph, thread(), approved=False)

        assert db.deleted_row_ids() == set()
        assert result["messages"][-1].content == "Добре, нічого не видаляю."
        assert graph.get_state(thread()).next == ()

    def test_model_learns_about_the_rejection(self):
        """Відмова — звичайне спостереження в тому самому конверті, що й помилки інструментів."""
        model = FakeModel(delete_test_orders("d1"), answer("Зрозумів."))
        resume(paused_graph(model), thread(), approved=False)

        [observation] = tool_messages(model.requests[1])
        assert observation.tool_call_id == "d1"
        envelope = json.loads(observation.content)
        assert envelope["status"] == "error"
        assert "відхил" in envelope["error"].lower()

    def test_rejection_says_who_decided(self):
        """«Відхилено людиною» модель прочитала як «кимось іншим» і відправила користувача до адміністратора.
        У відмові має бути сказано, що вирішив саме той, з ким вона розмовляє."""
        assert "користувач" in REJECTED.lower()

    def test_rejection_is_final(self):
        """Прогін 12.12: на «відхилив користувач» модель відповіла «потрібне підтвердження, підтвердьте дію».
        Відмова — уже рішення: у тексті має бути, що підтвердження більше не просять."""
        assert "не проси" in REJECTED.lower()

    def test_reject_answers_every_call_of_the_message(self):
        """На кожен tool_call має бути ToolMessage з тим самим id — інакше OpenAI відхилить наступний запит."""
        both = AIMessage(
            content="",
            tool_calls=[
                count_query("c1", "customer = 'TEST'").tool_calls[0],
                delete_test_orders("d1").tool_calls[0],
            ],
        )
        model = FakeModel(both, answer("Зрозумів."))
        resume(paused_graph(model), thread(), approved=False)

        assert {m.tool_call_id for m in tool_messages(model.requests[1])} == {"c1", "d1"}
        assert db.deleted_row_ids() == set()

    def test_repeating_a_rejected_delete_is_a_loop(self):
        """Модель після відмови пробує те саме — guard зупиняє як зациклення, нової паузи немає."""
        model = FakeModel(delete_test_orders("d1"), delete_test_orders("d2"))
        graph = paused_graph(model)
        result = resume(graph, thread(), approved=False)

        assert result["stop_reason"] == "loop"
        assert graph.get_state(thread()).next == ()
        assert db.deleted_row_ids() == set()


# ============================== Продовження ==============================


class TestResume:
    def test_resume_without_pause_is_an_error(self):
        """Немає паузи — немає що підтверджувати: помилка, а не мовчазний повторний прогін."""
        model = FakeModel(answer("Готово."))
        graph = build_graph(model, checkpointer=InMemorySaver(), allow_writes=True)
        run_agent(graph, "Привіт", thread())

        with pytest.raises(ValueError):
            resume(graph, thread(), approved=True)

    def test_pause_survives_restart(self, tmp_path):
        """Сценарій CLI: прогін зупинився, процес завершився; рішення людини — в новому процесі."""
        path = tmp_path / "agent.sqlite"
        conn = sqlite3.connect(path, check_same_thread=False)
        paused_graph(FakeModel(delete_test_orders()), SqliteSaver(conn))
        conn.close()

        conn = sqlite3.connect(path, check_same_thread=False)
        model = FakeModel(answer("Видалено."))  # нова модель — як після перезапуску
        graph = build_graph(model, checkpointer=SqliteSaver(conn), allow_writes=True)
        result = resume(graph, thread(), approved=True)
        conn.close()

        assert len(db.deleted_row_ids()) == TEST_ORDERS
        assert result["messages"][-1].content == "Видалено."


# ============================== Що побачить людина на паузі ==============================


def csv_rows() -> list[dict]:
    with config.SALES_CSV.open(encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


class TestDeletionPreview:
    """preview_deletion(table, where_clause) → {"rows": int, "revenue": float} або {"error": str}.

    Демо del1: модель видалила за списком row_id IN (61, 134, ...). Умова точна, але людина на паузі
    не може зрозуміти, що це тестові замовлення. CLI на паузі для кожного виклику delete_records
    рахує тією самою умовою, скільки рядків буде позначено і яку виручку вони дають — кодом,
    незалежно від того, як модель сформулювала умову. Нічого не видаляє.
    """

    def test_counts_rows_and_revenue_of_the_condition(self):
        test_rows = [r for r in csv_rows() if r["customer"] == "TEST"]
        preview = preview_deletion("sales", "customer = 'TEST'")

        assert preview["rows"] == len(test_rows) == TEST_ORDERS
        assert preview["revenue"] == pytest.approx(sum(float(r["revenue"]) for r in test_rows))

    def test_revenue_is_not_the_row_count(self):
        """У тестових замовлень ціна 1 грн, тож 20 рядків дають 20 грн — збіг, що ховає помилку.
        Ноутбуки з помилкою в ціні: 2 рядки, а виручка — сотні тисяч гривень."""
        typos = [r for r in csv_rows() if r["category"] == "ноутбуки" and float(r["unit_price"]) > 100000]
        preview = preview_deletion("sales", "category = 'ноутбуки' AND unit_price > 100000")

        assert preview["rows"] == len(typos) == 2
        assert preview["revenue"] == pytest.approx(sum(float(r["revenue"]) for r in typos))
        assert preview["revenue"] > 100_000

    def test_row_id_list_gives_the_same_picture(self):
        """Саме випадок del1: за номерами рядків людина бачить ті самі 20 рядків і їхню виручку."""
        ids = [i for i, r in enumerate(csv_rows(), start=1) if r["customer"] == "TEST"]
        by_ids = preview_deletion("sales", f"row_id IN ({', '.join(map(str, ids))})")
        assert by_ids == preview_deletion("sales", "customer = 'TEST'")

    def test_previews_nothing_changes(self):
        preview_deletion("sales", "customer = 'TEST'")
        assert db.deleted_row_ids() == set()

    def test_already_deleted_rows_are_not_counted(self):
        """Повторне видалення нічого нового не позначить — і прев'ю має показати 0, а не 20."""
        ok(delete_records, table="sales", where_clause="customer = 'TEST'")
        assert preview_deletion("sales", "customer = 'TEST'") == {"rows": 0, "revenue": 0.0}

    def test_bad_condition_is_an_error_not_a_crash(self):
        """Умову писала модель: якщо вона хибна, CLI має показати це людині, а не впасти."""
        preview = preview_deletion("sales", "region = 'Kyiv'")
        assert "Київ" in preview["error"]
