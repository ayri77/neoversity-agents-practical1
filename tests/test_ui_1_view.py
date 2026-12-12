"""UI, крок 1: що показати на екрані — без Streamlit.

Streamlit-сторінка (app.py) лише малює. Що саме малювати, вирішують дві функції в ui_view.py, і їх можна
перевірити звичайним pytest:

- chat_items(messages) → list[dict] — історія потоку ReAct у вигляді чату. На кожне питання людини — два
  елементи:
  - {"role": "user", "text": <питання>};
  - {"role": "assistant", "text": <відповідь>, "tools": [{"name", "args", "status"}, ...]}:
    - text — content останньої відповіді моделі без викликів інструментів у цьому ході; повідомлення guard
      про зупинку теж таке. Якщо такої ще немає (граф на паузі) — "";
    - tools — усі виклики інструментів цього ходу по порядку; status — "ok" або "error" з конверта
      ToolMessage з тим самим tool_call_id; None, якщо результату ще немає (виклик чекає підтвердження);
      "rejected" — якщо людина відхилила виклик (у конверті помилка рівно agent.REJECTED). Відмова — рішення
      людини, а не збій інструмента, і в чаті має читатися саме так;
    - decisions — рішення людини в цьому ході: по елементу на кожен виклик інструмента, що змінює дані
      (agent.WRITE_TOOL_NAMES), на який уже є результат: {"name", "args", "status", "deleted", "error"}:
      - status "rejected" — людина відхилила; "ok" — підтвердила й виконано; "error" — підтвердила, але
        інструмент повернув помилку;
      - deleted — data["deleted"] з конверта при "ok", інакше None; error — текст помилки при "error", інакше None.
      Виклик на паузі (результату ще немає) сюди не потрапляє: його показує pending_calls.
      Після рішення блок паузи зникає, тож лише так у чаті видно, що людину питали і що вона відповіла.
  Ходи не змішуються: друге питання в тому самому потоці має лише свої інструменти.
- pending_calls(snapshot) → list[dict] — що людина підтверджує на паузі. snapshot — graph.get_state(config).
  - snapshot.next != ("write_tools",) → [];
  - інакше по елементу на кожен виклик останньої відповіді моделі: {"name", "args", "preview"};
    preview — preview_deletion(table, where_clause) для delete_records, None для інших інструментів.

Граф — справжній build_graph з FakeModel і InMemorySaver, тож повідомлення такі самі, як у живому прогоні.
"""

import json

from fakes import FakeModel, answer, count_query, tool_call
from langchain_core.messages import AIMessage, HumanMessage, ToolMessage
from langgraph.checkpoint.memory import InMemorySaver
from tool_helpers import FACTS

from agent import REJECTED, build_graph, preview_deletion, resume, run_agent
from safety import STOP_REASONS
from ui_view import chat_items, pending_calls

COUNT_QUESTION = "Скільки рядків у таблиці sales?"
DELETE_QUESTION = "Видали тестові замовлення"
TEST_ORDERS = FACTS["data_errors"]["test_orders"]
TEST_CONDITION = "customer = 'TEST'"


def thread(thread_id: str = "ui1") -> dict:
    return {"configurable": {"thread_id": thread_id}}


def new_graph(model: FakeModel):
    return build_graph(model, checkpointer=InMemorySaver(), allow_writes=True)


def messages(graph) -> list:
    return graph.get_state(thread()).values["messages"]


def delete_call(call_id: str = "d1", where_clause: str = TEST_CONDITION) -> AIMessage:
    return tool_call("delete_records", call_id, table="sales", where_clause=where_clause)


def paused(*replies: AIMessage):
    """Граф, доведений до паузи перед видаленням."""
    graph = new_graph(FakeModel(*replies))
    run_agent(graph, DELETE_QUESTION, thread())
    return graph


# ============================== chat_items ==============================


class TestChatItems:
    def test_empty_history_is_an_empty_chat(self):
        assert chat_items([]) == []

    def test_question_and_answer(self):
        graph = new_graph(FakeModel(count_query("c1"), answer("4002 рядки.")))
        run_agent(graph, COUNT_QUESTION, thread())

        user, assistant = chat_items(messages(graph))
        assert user == {"role": "user", "text": COUNT_QUESTION}
        assert assistant["role"] == "assistant"
        assert assistant["text"] == "4002 рядки."

    def test_tools_of_the_turn_with_status(self):
        graph = new_graph(FakeModel(count_query("c1"), answer("4002 рядки.")))
        run_agent(graph, COUNT_QUESTION, thread())

        tools = chat_items(messages(graph))[1]["tools"]
        assert tools == [
            {"name": "run_query", "args": count_query("c1").tool_calls[0]["args"], "status": "ok"},
        ]

    def test_failed_tool_has_error_status(self):
        """Людина бачить, що модель помилилась і виправилась: інакше в чаті лише гладка відповідь."""
        wrong = count_query("c1", "category = 'Ноутбуки'")
        right = count_query("c2", "category = 'ноутбуки'")
        graph = new_graph(FakeModel(wrong, right, answer("Ноутбуків стільки-то.")))
        run_agent(graph, "Скільки рядків з ноутбуками?", thread())

        statuses = [t["status"] for t in chat_items(messages(graph))[1]["tools"]]
        assert statuses == ["error", "ok"]

    def test_several_calls_in_one_reply_keep_their_order(self):
        both = AIMessage(
            content="",
            tool_calls=[count_query("c1").tool_calls[0], count_query("c2", TEST_CONDITION).tool_calls[0]],
        )
        graph = new_graph(FakeModel(both, answer("Готово.")))
        run_agent(graph, COUNT_QUESTION, thread())

        tools = chat_items(messages(graph))[1]["tools"]
        assert [t["args"].get("where_clause") for t in tools] == [None, TEST_CONDITION]
        assert [t["status"] for t in tools] == ["ok", "ok"]

    def test_turns_do_not_mix(self):
        """Друге питання в тому самому потоці: чотири елементи, у другої відповіді — лише свої інструменти."""
        model = FakeModel(count_query("c1"), answer("4002 рядки."), answer("Будь ласка."))
        graph = new_graph(model)
        run_agent(graph, COUNT_QUESTION, thread())
        run_agent(graph, "Дякую!", thread())

        items = chat_items(messages(graph))
        assert [i["role"] for i in items] == ["user", "assistant", "user", "assistant"]
        assert items[2]["text"] == "Дякую!"
        assert items[3] == {"role": "assistant", "text": "Будь ласка.", "tools": [], "decisions": []}

    def test_guard_stop_is_shown_as_the_answer(self):
        """Повтор того самого виклику — guard зупиняє прогін; людина має побачити чому, а не порожнечу."""
        graph = new_graph(FakeModel(count_query("c1"), count_query("c2")))
        run_agent(graph, COUNT_QUESTION, thread())

        assert chat_items(messages(graph))[1]["text"] == STOP_REASONS["loop"]

    def test_paused_turn_has_no_answer_yet(self):
        graph = paused(count_query("c1", TEST_CONDITION), delete_call())

        assistant = chat_items(messages(graph))[1]
        assert assistant["text"] == ""
        assert [(t["name"], t["status"]) for t in assistant["tools"]] == [("run_query", "ok"), ("delete_records", None)]

    def test_rejected_delete_has_rejected_status(self):
        """Відмову людини видно з самого стану потоку, тож вона на екрані й після перезавантаження сторінки."""
        graph = paused(delete_call(), answer("Добре, нічого не видаляю."))
        resume(graph, thread(), approved=False)

        assistant = chat_items(messages(graph))[1]
        assert assistant["tools"][-1]["status"] == "rejected"
        assert assistant["text"] == "Добре, нічого не видаляю."

    def test_every_call_of_a_rejected_reply_is_rejected(self):
        """resume(approved=False) відповідає відмовою на кожен виклик паузи — і всі вони «відхилені»."""
        both = AIMessage(
            content="",
            tool_calls=[count_query("c1", TEST_CONDITION).tool_calls[0], delete_call().tool_calls[0]],
        )
        graph = paused(both, answer("Добре."))
        resume(graph, thread(), approved=False)

        assert [t["status"] for t in chat_items(messages(graph))[1]["tools"]] == ["rejected", "rejected"]

    def test_other_errors_are_not_a_rejection(self):
        """Помилка інструмента, навіть зі словом «відхилено», — це error: відмова лише від людини."""
        history = [
            HumanMessage(COUNT_QUESTION),
            count_query("c1"),
            ToolMessage(
                '{"status": "error", "error": "Запит відхилено: невідома колонка"}',
                tool_call_id="c1",
                name="run_query",
            ),
            answer("Не вийшло."),
        ]

        assert chat_items(history)[1]["tools"][0]["status"] == "error"

    def test_rejection_text_is_the_one_from_agent(self):
        """Відмову впізнаємо за тим самим текстом, який пише resume — не за копією."""
        history = [
            HumanMessage(DELETE_QUESTION),
            delete_call(),
            ToolMessage(
                json.dumps({"status": "error", "error": REJECTED}, ensure_ascii=False),
                tool_call_id="d1",
                name="delete_records",
            ),
            answer("Добре."),
        ]

        assert chat_items(history)[1]["tools"][0]["status"] == "rejected"

    def test_tool_result_that_is_not_an_envelope_is_an_error(self):
        """Виняток усередині інструмента ToolNode повертає текстом, не конвертом: це теж помилка, а не збій UI."""
        history = [
            HumanMessage(COUNT_QUESTION),
            count_query("c1"),
            ToolMessage("Error: щось зламалося", tool_call_id="c1", name="run_query"),
            answer("Не вийшло порахувати."),
        ]

        assert chat_items(history)[1]["tools"][0]["status"] == "error"

    def test_approved_delete_has_ok_status(self):
        graph = paused(delete_call(), answer("Видалено."))
        resume(graph, thread(), approved=True)

        assistant = chat_items(messages(graph))[1]
        assert assistant["tools"][-1]["status"] == "ok"
        assert assistant["text"] == "Видалено."


# ============================== Рішення людини в чаті ==============================


class TestDecisions:
    def test_no_decisions_without_writes(self):
        graph = new_graph(FakeModel(count_query("c1"), answer("4002 рядки.")))
        run_agent(graph, COUNT_QUESTION, thread())

        assert chat_items(messages(graph))[1]["decisions"] == []

    def test_paused_call_is_not_a_decision_yet(self):
        graph = paused(count_query("c1", TEST_CONDITION), delete_call())

        assert chat_items(messages(graph))[1]["decisions"] == []

    def test_rejection_is_a_decision(self):
        graph = paused(delete_call(), answer("Добре, нічого не видаляю."))
        resume(graph, thread(), approved=False)

        assert chat_items(messages(graph))[1]["decisions"] == [
            {
                "name": "delete_records",
                "args": {"table": "sales", "where_clause": TEST_CONDITION},
                "status": "rejected",
                "deleted": None,
                "error": None,
            }
        ]

    def test_approval_shows_how_many_rows_were_marked(self):
        graph = paused(delete_call(), answer("Видалено."))
        resume(graph, thread(), approved=True)

        (decision,) = chat_items(messages(graph))[1]["decisions"]
        assert decision["status"] == "ok"
        assert decision["deleted"] == TEST_ORDERS
        assert decision["error"] is None

    def test_approved_but_failed_delete_shows_the_error(self):
        """Людина підтвердила, але умова з помилкою: дані не змінено, і людина має це побачити."""
        graph = paused(delete_call(where_clause="category = 'Ноутбуки'"), answer("Не вийшло."))
        resume(graph, thread(), approved=True)

        (decision,) = chat_items(messages(graph))[1]["decisions"]
        assert decision["status"] == "error"
        assert decision["deleted"] is None
        assert "Ноутбуки" in decision["error"]

    def test_only_write_calls_are_decisions(self):
        """Відмова відповідає на всі виклики паузи, але рішенням людини є лише видалення."""
        both = AIMessage(
            content="",
            tool_calls=[count_query("c1", TEST_CONDITION).tool_calls[0], delete_call().tool_calls[0]],
        )
        graph = paused(both, answer("Добре."))
        resume(graph, thread(), approved=False)

        assert [d["name"] for d in chat_items(messages(graph))[1]["decisions"]] == ["delete_records"]

    def test_decisions_stay_in_their_turn(self):
        graph = paused(delete_call(), answer("Добре, нічого не видаляю."), answer("Будь ласка."))
        resume(graph, thread(), approved=False)
        run_agent(graph, "Дякую!", thread())

        items = chat_items(messages(graph))
        assert len(items[1]["decisions"]) == 1
        assert items[3]["decisions"] == []


# ============================== pending_calls ==============================


class TestPendingCalls:
    def test_nothing_to_confirm_without_a_pause(self):
        graph = new_graph(FakeModel(count_query("c1"), answer("4002 рядки.")))
        run_agent(graph, COUNT_QUESTION, thread())

        assert pending_calls(graph.get_state(thread())) == []

    def test_delete_comes_with_a_preview(self):
        graph = paused(delete_call())

        (pending,) = pending_calls(graph.get_state(thread()))
        assert pending["name"] == "delete_records"
        assert pending["args"] == {"table": "sales", "where_clause": TEST_CONDITION}
        assert pending["preview"] == preview_deletion("sales", TEST_CONDITION)
        assert pending["preview"]["rows"] == TEST_ORDERS

    def test_other_calls_in_the_paused_reply_have_no_preview(self):
        both = AIMessage(
            content="",
            tool_calls=[count_query("c1", TEST_CONDITION).tool_calls[0], delete_call().tool_calls[0]],
        )
        graph = paused(both)

        pending = pending_calls(graph.get_state(thread()))
        assert [p["name"] for p in pending] == ["run_query", "delete_records"]
        assert pending[0]["preview"] is None
        assert pending[1]["preview"]["rows"] == TEST_ORDERS

    def test_bad_condition_shows_the_error(self):
        """Умову з помилкою людина теж має побачити до рішення, а не після."""
        graph = paused(delete_call(where_clause="category = 'Ноутбуки'"))

        (pending,) = pending_calls(graph.get_state(thread()))
        assert "error" in pending["preview"]

    def test_delete_without_a_condition_shows_an_error(self):
        """Аргументи пише модель, а схема перевіряє їх лише під час виконання — тобто вже після паузи."""
        graph = paused(tool_call("delete_records", "d1", table="sales"))

        (pending,) = pending_calls(graph.get_state(thread()))
        assert "error" in pending["preview"]

    def test_nothing_to_confirm_after_the_decision(self):
        graph = paused(delete_call(), answer("Видалено."))
        resume(graph, thread(), approved=True)

        assert pending_calls(graph.get_state(thread())) == []
