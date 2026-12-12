"""Схеми планування: план від planner і рішення replanner після кожного кроку."""

from typing import Literal

from pydantic import BaseModel, Field

REPLAN_ACTIONS = Literal["continue", "replan", "finish"]


class Plan(BaseModel):
    """План розв'язання запиту користувача."""

    goal: str = Field(description="Мета: що саме треба з'ясувати для користувача, одним реченням.")
    steps: list[str] = Field(
        description="Кроки по порядку. Кожен крок — одна дія, яку можна виконати одним-двома викликами інструментів."
    )


class ReplanDecision(BaseModel):
    """Рішення після виконаного кроку: що робити з рештою плану."""

    # reasoning стоїть першим: модель заповнює поля по порядку, тож рішення ухвалює вже після міркування
    reasoning: str = Field(description="Чому обрано саме цю дію, коротко.")
    action: REPLAN_ACTIONS = Field(
        description="continue - виконувати наступний крок без змін, "
        "replan - змінити кроки, що лишилися, "
        "finish - даних уже досить для відповіді, решту кроків не виконувати"
    )
    updated_steps: list[str] | None = Field(
        default=None,
        description="Лише якщо action = replan: кроки, що лишилися, по порядку. Виконані кроки не повторюй.",
    )
