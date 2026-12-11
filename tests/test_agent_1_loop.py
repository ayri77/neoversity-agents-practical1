"""Крок 2, частина 1 із 3: ReAct-цикл модель → інструменти → модель.

Що має бути в agent.py (тести знають лише це):
- build_graph(llm) → скомпільований граф LangGraph. llm — об'єкт з invoke(список повідомлень) → AIMessage,
  уже прив'язаний до інструментів (bind_tools робиться поза графом). Тести підставляють FakeModel.
- run_agent(graph, question) → кінцевий стан: messages, steps (скільки разів викликали модель),
  stop_reason (None, якщо модель відповіла сама).

Модель ніколи не викликається по мережі: відповіді заздалегідь записані у FakeModel.
"""

import json

from fakes import FakeModel, answer, tool_call
from langchain_core.messages import AIMessage, HumanMessage, SystemMessage, ToolMessage

from agent import build_graph, run_agent


def run(model: FakeModel, question: str = "Яка виручка по місяцях?") -> dict:
    return run_agent(build_graph(model), question)


def monthly_revenue(call_id: str = "c1") -> AIMessage:
    return tool_call("run_query", call_id, table="sales", columns=["month"], aggregation="SUM(revenue)")


class TestReActLoop:
    def test_tool_result_goes_back_to_the_model(self):
        """Суть ReAct: модель викликала інструмент → результат повернувся їй → вона відповіла."""
        model = FakeModel(monthly_revenue(), answer("Найбільша виручка — у листопаді."))
        result = run(model)

        assert model.calls == 2
        second_request = model.requests[1]
        tool_messages = [m for m in second_request if isinstance(m, ToolMessage)]
        assert len(tool_messages) == 1
        assert json.loads(tool_messages[0].content)["status"] == "ok"

        assert result["messages"][-1].content == "Найбільша виручка — у листопаді."
        assert result["steps"] == 2
        assert result["stop_reason"] is None

    def test_history_starts_with_the_question(self):
        result = run(FakeModel(answer("Готово.")), "Скільки рядків у даних?")
        assert isinstance(result["messages"][0], HumanMessage)
        assert result["messages"][0].content == "Скільки рядків у даних?"

    def test_answer_without_tools_ends_the_run(self):
        """Модель може відповісти одразу, без інструментів: тоді один крок і жодного ToolMessage."""
        result = run(FakeModel(answer("Це питання не про дані.")))
        assert result["steps"] == 1
        assert not any(isinstance(m, ToolMessage) for m in result["messages"])

    def test_tool_error_is_an_observation_not_a_crash(self):
        """Помилка інструмента — звичайна відповідь: модель бачить її і може виправитися."""
        bad_call = tool_call("run_query", "c1", table="users", columns=["month"], aggregation="SUM(revenue)")
        model = FakeModel(bad_call, monthly_revenue("c2"), answer("Виправив таблицю."))
        result = run(model)

        error = next(m for m in model.requests[1] if isinstance(m, ToolMessage))
        assert json.loads(error.content)["status"] == "error"
        assert result["stop_reason"] is None
        assert result["messages"][-1].content == "Виправив таблицю."


class TestSystemPrompt:
    def test_model_gets_the_system_prompt_first(self):
        model = FakeModel(answer("Готово."))
        run(model)
        first = model.requests[0][0]
        assert isinstance(first, SystemMessage)
        assert len(first.content) > 200, "промпт аналітика: які інструменти, у якому порядку, що не можна"

    def test_system_prompt_is_not_stored_in_history(self):
        """Промпт додається до кожного запиту, а в історію не потрапляє: інакше він множився б щокроку."""
        result = run(FakeModel(monthly_revenue(), answer("Готово.")))
        assert not any(isinstance(m, SystemMessage) for m in result["messages"])
