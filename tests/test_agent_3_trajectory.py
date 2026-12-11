"""Крок 2, частина 3 із 3: JSON-лог траєкторії для post-mortem аналізу.

Що має бути в trajectory.py:
- build_trajectory(result) → dict, де result — кінцевий стан з run_agent:
    {
      "question": "...",
      "stop_reason": null | "loop" | "step_limit" | "timeout",
      "steps": 2,
      "trajectory": [
        {"step": 1, "type": "user",  "content": "..."},
        {"step": 2, "type": "model", "content": "...", "tool_calls": [{"id": "...", "tool": "...", "args": {...}}]},
        {"step": 3, "type": "tool",  "call_id": "...", "tool": "...", "status": "ok" | "error", "output": {...}},
        {"step": 4, "type": "final", "content": "..."}
      ]
    }
  status і output — розібраний конверт інструмента; final — останнє повідомлення прогону.
- save_trajectory(result, path=None) пише цей dict у JSON (за замовчуванням config.TRAJECTORY_PATH).
"""

import json

from fakes import FakeModel, answer, count_query, tool_call

from agent import build_graph, run_agent
from trajectory import build_trajectory, save_trajectory


def run(model: FakeModel, question: str = "Скільки рядків у даних?") -> dict:
    return run_agent(build_graph(model), question)


def test_steps_follow_the_react_loop():
    trajectory = build_trajectory(run(FakeModel(count_query("c1"), answer("Усього 4002 рядки."))))
    assert [s["type"] for s in trajectory["trajectory"]] == ["user", "model", "tool", "final"]
    assert [s["step"] for s in trajectory["trajectory"]] == [1, 2, 3, 4]


def test_header_describes_the_run():
    trajectory = build_trajectory(run(FakeModel(answer("Готово.")), "Яка виручка за рік?"))
    assert trajectory["question"] == "Яка виручка за рік?"
    assert trajectory["stop_reason"] is None
    assert trajectory["steps"] == 1


def test_model_step_records_the_call():
    trajectory = build_trajectory(run(FakeModel(count_query("c1", "region = 'Київ'"), answer("Готово."))))
    model_step = trajectory["trajectory"][1]
    assert model_step["tool_calls"] == [
        {
            "id": "c1",
            "tool": "run_query",
            "args": {"table": "sales", "columns": [], "aggregation": "COUNT(*)", "where_clause": "region = 'Київ'"},
        }
    ]


def test_tool_step_unpacks_the_envelope():
    """status з конверта, а не «success» від ToolNode: інакше помилка інструмента в лозі виглядала б успіхом."""
    bad = tool_call("run_query", "c1", table="users", columns=["month"], aggregation="SUM(revenue)")
    trajectory = build_trajectory(run(FakeModel(count_query("c0"), bad, answer("Готово."))))
    tool_steps = [s for s in trajectory["trajectory"] if s["type"] == "tool"]

    assert [s["status"] for s in tool_steps] == ["ok", "error"]
    assert tool_steps[0]["call_id"] == "c0"
    assert tool_steps[0]["tool"] == "run_query"
    assert "result_id" in tool_steps[0]["output"]["data"]
    assert "users" in tool_steps[1]["output"]["error"]


def test_stopped_run_is_logged_with_its_reason():
    trajectory = build_trajectory(run(FakeModel(count_query("c1"), count_query("c2"))))
    assert trajectory["stop_reason"] == "loop"
    assert trajectory["trajectory"][-1]["type"] == "final"


def test_saved_file_is_readable_json(tmp_path):
    path = tmp_path / "trajectory.json"
    result = run(FakeModel(count_query("c1"), answer("Усього 4002 рядки.")))
    save_trajectory(result, path)

    saved = json.loads(path.read_text(encoding="utf-8"))
    assert saved == build_trajectory(result)
    assert "Усього 4002 рядки." in path.read_text(encoding="utf-8"), "кирилиця без \\u-екранування"
