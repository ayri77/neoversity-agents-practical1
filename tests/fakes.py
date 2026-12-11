"""Підроблені моделі для тестів графа: без мережі й без ключа OpenAI.

Граф отримує модель ззовні (build_graph(llm)), тож у тестах замість ChatOpenAI підставляється
об'єкт із тим самим методом invoke, що віддає заздалегідь підготовлені відповіді.
"""

import time

from langchain_core.messages import AIMessage


class FakeModel:
    """Повертає готові відповіді по черзі й запам'ятовує кожен запит."""

    def __init__(self, *replies: AIMessage) -> None:
        self.replies = list(replies)
        self.requests: list[list] = []  # що модель отримала на кожному кроці

    def invoke(self, request: list) -> AIMessage:
        self.requests.append(list(request))
        if not self.replies:
            raise AssertionError("граф викликав модель більше разів, ніж підготовлено відповідей")
        return self.replies.pop(0)

    @property
    def calls(self) -> int:
        return len(self.requests)


class SlowModel(FakeModel):
    """Те саме, але кожна відповідь «думає» delay секунд: для перевірки тайм-ауту прогону."""

    def __init__(self, delay: float, *replies: AIMessage) -> None:
        super().__init__(*replies)
        self.delay = delay

    def invoke(self, request: list) -> AIMessage:
        time.sleep(self.delay)
        return super().invoke(request)


def tool_call(name: str, call_id: str, **args) -> AIMessage:
    """Відповідь моделі з одним викликом інструмента."""
    return AIMessage(content="", tool_calls=[{"name": name, "args": args, "id": call_id}])


def answer(text: str) -> AIMessage:
    """Фінальна відповідь моделі: текст без викликів інструментів."""
    return AIMessage(content=text)


def count_query(call_id: str, where_clause: str | None = None) -> AIMessage:
    """Виклик run_query з COUNT(*): швидкий, без мережі; різні where_clause — різні виклики."""
    args = {"table": "sales", "columns": [], "aggregation": "COUNT(*)"}
    if where_clause is not None:
        args["where_clause"] = where_clause
    return tool_call("run_query", call_id, **args)
