"""Крок 2, частина 2 із 3: захист — повтор виклику, ліміт кроків, тайм-аут прогону.

Правила:
- зупиняє лише відповідь з викликами інструментів: фінальну відповідь моделі приймаємо завжди;
- stop_reason — "loop", "step_limit" або "timeout"; None, якщо модель відповіла сама;
- після зупинки останнє повідомлення — AIMessage без викликів і з текстом: прогін завжди закінчується
  відповіддю, а не обірваним викликом;
- межі читаються з config у момент перевірки (config.MAX_STEPS, config.AGENT_TIMEOUT_S),
  тож тести зменшують їх через monkeypatch.
"""

from fakes import FakeModel, SlowModel, answer, count_query
from langchain_core.messages import AIMessage, ToolMessage

import config
from agent import build_graph, run_agent


def run(model: FakeModel) -> dict:
    return run_agent(build_graph(model), "Скільки рядків у даних?")


def tool_results(result: dict) -> int:
    return sum(isinstance(m, ToolMessage) for m in result["messages"])


def assert_ends_with_an_answer(result: dict) -> None:
    last = result["messages"][-1]
    assert isinstance(last, AIMessage)
    assert not last.tool_calls
    assert last.content.strip()


def test_limits_from_the_assignment():
    assert config.MAX_STEPS == 10
    assert config.AGENT_TIMEOUT_S == 120


class TestRepeat:
    def test_same_call_twice_is_a_loop(self):
        """Той самий інструмент з тими самими аргументами — модель ходить по колу. Повтор не виконується."""
        model = FakeModel(count_query("c1"), count_query("c2"), answer("не має дійти"))
        result = run(model)

        assert result["stop_reason"] == "loop"
        assert model.calls == 2
        assert tool_results(result) == 1
        assert_ends_with_an_answer(result)

    def test_same_tool_with_other_arguments_is_not_a_loop(self):
        model = FakeModel(count_query("c1"), count_query("c2", "region = 'Київ'"), answer("Готово."))
        result = run(model)
        assert result["stop_reason"] is None
        assert tool_results(result) == 2


class TestStepLimit:
    def test_stops_after_max_steps_model_calls(self, monkeypatch):
        monkeypatch.setattr(config, "MAX_STEPS", 3)
        calls = [count_query(f"c{i}", f"quantity > {i}") for i in range(5)]  # усі різні — не повтор
        model = FakeModel(*calls, answer("не має дійти"))
        result = run(model)

        assert result["stop_reason"] == "step_limit"
        assert model.calls == 3
        assert tool_results(result) == 2
        assert_ends_with_an_answer(result)

    def test_answer_on_the_last_step_is_accepted(self, monkeypatch):
        """Ліміт стримує нові виклики, а не відповідь: відповідь на останньому кроці — успіх."""
        monkeypatch.setattr(config, "MAX_STEPS", 2)
        result = run(FakeModel(count_query("c1"), answer("Усього 4002 рядки.")))
        assert result["stop_reason"] is None
        assert result["messages"][-1].content == "Усього 4002 рядки."


class TestTimeout:
    def test_stops_when_the_run_takes_too_long(self, monkeypatch):
        monkeypatch.setattr(config, "AGENT_TIMEOUT_S", 0.1)
        model = SlowModel(0.2, count_query("c1"), answer("не має дійти"))
        result = run(model)

        assert result["stop_reason"] == "timeout"
        assert tool_results(result) == 0
        assert_ends_with_an_answer(result)

    def test_answer_after_the_deadline_is_accepted(self, monkeypatch):
        """Відповідь уже отримано — зупиняти нічого; час вийшов лише для нових викликів."""
        monkeypatch.setattr(config, "AGENT_TIMEOUT_S", 0.1)
        result = run(SlowModel(0.2, answer("Готово.")))
        assert result["stop_reason"] is None
        assert result["messages"][-1].content == "Готово."
