"""Траєкторія прогону: кроки user / model / tool / final з історії повідомлень."""

import json
from pathlib import Path

from langchain_core.messages import AIMessage, HumanMessage, ToolMessage

import config


def _tool_result(message: ToolMessage) -> dict:
    """Поля кроку tool; call_id пов'язує результат із викликом."""

    try:
        envelope = json.loads(message.content)
    except json.JSONDecodeError:
        envelope = {"status": "error", "error": message.content}
    return {
        "call_id": message.tool_call_id,
        "tool": message.name,
        "status": envelope["status"],
        "output": envelope,
    }


def _model_calls(message: AIMessage) -> list[dict]:
    """Виклики інструментів з однієї відповіді моделі; без викликів — порожній список."""
    calls = []
    for tool_call in message.tool_calls:
        calls.append(
            {
                "id": tool_call["id"],
                "tool": tool_call["name"],
                "args": tool_call["args"],
            }
        )
    return calls


def _trajectory_steps(messages: list) -> list[dict]:
    """Пронумеровані кроки траєкторії; останнє повідомлення завжди стає final."""
    steps = []
    for n, message in enumerate(messages, start=1):
        step = {
            "step": n,
            "type": None,
        }
        if n == len(messages):
            step.update(type="final", content=message.content)
        elif isinstance(message, HumanMessage):
            step.update(type="user", content=message.content)
        elif isinstance(message, AIMessage):
            step.update(
                type="model",
                content=message.text,
                tool_calls=_model_calls(message),
            )
        elif isinstance(message, ToolMessage):
            step.update(type="tool", **_tool_result(message))
        else:
            raise ValueError(f"Невідома подія: {type(message).__name__}")
        steps.append(step)

    return steps


def build_trajectory(result: dict) -> dict:
    """Зібрати траєкторію прогону: заголовок і пронумеровані кроки"""

    record = {
        "question": result["messages"][0].content,
        "stop_reason": result["stop_reason"],
        "steps": result["steps"],
        "trajectory": _trajectory_steps(result["messages"]),
    }

    return record


def save_trajectory(result: dict, path: Path | None = None) -> None:
    """Записати траєкторію прогону у path, за замовчуванням config.TRAJECTORY_PATH."""
    trajectory = build_trajectory(result)

    path = path or config.TRAJECTORY_PATH
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(trajectory, f, ensure_ascii=False, indent=2)
