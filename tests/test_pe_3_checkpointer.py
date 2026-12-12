"""Крок 4.3: стан прогону в SqliteSaver — збереження, get_state() і відновлення.

Кожен тест бере окремий файл бази в tmp_path. «Перезапуск процесу» імітуємо так: закриваємо
з'єднання, відкриваємо нове до того самого файлу і збираємо граф заново, з новими моделями.
"""

import sqlite3

import pytest
from fakes import FakeModel, answer
from langgraph.checkpoint.sqlite import SqliteSaver

from agent import build_graph as build_agent_graph
from plan_execute import build_graph, new_question
from planning import Plan, ReplanDecision

QUERY = "Яка виручка по місяцях?"


def thread(thread_id: str = "t1") -> dict:
    return {"configurable": {"thread_id": thread_id}}


def continue_() -> ReplanDecision:
    return ReplanDecision(reasoning="Міркування", action="continue")


def open_graph(db_path, plans=(), decisions=(), step_answers=(), finals=()):
    """Граф з SqliteSaver на файлі db_path і підробленими моделями; повертає (граф, з'єднання, моделі)."""
    conn = sqlite3.connect(db_path, check_same_thread=False)
    models = {
        "planner": FakeModel(*plans),
        "executor": FakeModel(*[answer(a) for a in step_answers]),
        "replanner": FakeModel(*decisions),
        "responder": FakeModel(*[answer(f) for f in finals]),
    }
    graph = build_graph(
        models["planner"],
        build_agent_graph(models["executor"]),
        models["replanner"],
        models["responder"],
        SqliteSaver(conn),
    )
    return graph, conn, models


@pytest.fixture
def db(tmp_path):
    return tmp_path / "checkpoints.sqlite"


def test_new_question_resets_the_run_but_not_history():
    """Нове питання в тому самому thread: план і кроки з нуля, history не чіпаємо (її немає у вхідних даних)."""
    initial = new_question(QUERY)

    assert initial["query"] == QUERY
    assert initial["plan"] == [] and initial["replans"] == 0
    assert initial["stop_reason"] is None and initial["response"] is None
    assert initial["past_steps"] is None, "None скидає накопичені кроки попереднього питання"
    assert "history" not in initial


def test_state_survives_restart(db):
    """Прогін завершився, процес «перезапустили»: get_state() з нового з'єднання бачить увесь стан."""
    graph, conn, _ = open_graph(
        db,
        plans=[Plan(goal="Мета", steps=["крок 1"])],
        decisions=[continue_()],
        step_answers=["відповідь 1"],
        finals=["Підсумок"],
    )
    graph.invoke(new_question(QUERY), thread())
    conn.close()

    graph, conn, _ = open_graph(db)
    snapshot = graph.get_state(thread())
    conn.close()

    assert snapshot.next == (), "прогін завершено — далі нічого"
    assert snapshot.values["response"] == "Підсумок"
    assert [s["step"] for s in snapshot.values["past_steps"]] == ["крок 1"]
    assert snapshot.values["history"] == [{"query": QUERY, "answer": "Підсумок"}]


def test_resume_after_crash(db):
    """Процес упав на другому кроці. Після перезапуску invoke(None) продовжує з місця падіння:
    planner і перший крок не повторюються — їхні результати взято з бази."""
    plan = Plan(goal="Мета", steps=["крок 1", "крок 2"])
    # у виконавця підготовлено лише одну відповідь: на другому кроці FakeModel кидає виняток — «падіння»
    graph, conn, _ = open_graph(db, plans=[plan], decisions=[continue_()], step_answers=["відповідь 1"])
    with pytest.raises(AssertionError):
        graph.invoke(new_question(QUERY), thread())
    conn.close()

    graph, conn, models = open_graph(db, decisions=[continue_()], step_answers=["відповідь 2"], finals=["Підсумок"])
    snapshot = graph.get_state(thread())
    assert snapshot.next == ("executor",), "стан збережено перед кроком, що впав"
    assert [s["step"] for s in snapshot.values["past_steps"]] == ["крок 1"]

    result = graph.invoke(None, thread())
    conn.close()

    assert [s["answer"] for s in result["past_steps"]] == ["відповідь 1", "відповідь 2"]
    assert result["response"] == "Підсумок"
    assert models["planner"].calls == 0, "план узято з бази, planner не викликався"
    assert models["executor"].calls == 1, "повторено лише крок, що впав"


def test_second_question_in_the_same_thread(db):
    """Друге питання: кроки — лише його, history — обидва, planner бачить перше питання і відповідь."""
    plans = [Plan(goal="Мета 1", steps=["крок А"]), Plan(goal="Мета 2", steps=["крок Б"])]
    graph, conn, models = open_graph(
        db,
        plans=plans,
        decisions=[continue_(), continue_()],
        step_answers=["відповідь А", "відповідь Б"],
        finals=["Підсумок 1", "Підсумок 2"],
    )
    graph.invoke(new_question(QUERY), thread())
    result = graph.invoke(new_question("А прогноз?"), thread())
    conn.close()

    assert [s["step"] for s in result["past_steps"]] == ["крок Б"]
    assert [h["query"] for h in result["history"]] == [QUERY, "А прогноз?"]
    second_request = "\n".join(m.content for m in models["planner"].requests[1])
    assert QUERY in second_request and "Підсумок 1" in second_request


def test_threads_are_independent(db):
    plans = [Plan(goal="Мета", steps=["крок"])] * 2
    graph, conn, models = open_graph(
        db, plans=plans, decisions=[continue_()] * 2, step_answers=["a", "b"], finals=["Підсумок 1", "Підсумок 2"]
    )
    graph.invoke(new_question(QUERY), thread("t1"))
    result = graph.invoke(new_question("Інше питання"), thread("t2"))
    conn.close()

    assert result["history"] == [{"query": "Інше питання", "answer": "Підсумок 2"}]
    assert "Підсумок 1" not in "\n".join(m.content for m in models["planner"].requests[1])
