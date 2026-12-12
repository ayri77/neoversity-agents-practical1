import json
import operator
import sqlite3
import sys
import time
from functools import partial
from typing import Annotated, Literal, TypedDict

from langchain_core.messages import AIMessage, HumanMessage, SystemMessage, ToolMessage
from langchain_core.runnables import Runnable
from langgraph.checkpoint.base import BaseCheckpointSaver
from langgraph.checkpoint.sqlite import SqliteSaver
from langgraph.graph import END, START, StateGraph
from langgraph.types import Command

import config
import result_store
from agent import LLM_TOOLS, _make_llm, prepare_agent, run_agent
from planning import Plan, ReplanDecision
from prompts import PLANNER_PROMPT, REPLANNER_PROMPT, RESPONDER_PROMPT, schema_fields, tools_menu

RUN_STOP_REASONS = {
    "step_limit": "Прогін зупинено: вичерпано ліміт виконаних кроків плану.",
    "time_limit": "Прогін зупинено: вичерпано бюджет часу виконавця.",
}
OFF_TOPIC_ANSWER = "Запит не стосується аналізу продажів, тож план не складено."


def add_or_reset(old: list, new: list | None) -> list:
    return [] if new is None else old + new


class PlanExecuteState(TypedDict):
    """State of the plan execution."""

    query: str
    goal: str
    plan: list[str]
    past_steps: Annotated[list[dict], add_or_reset]
    replans: int  # скільки разів replanner уже змінив план; межа — config.MAX_REPLANS
    stop_reason: str | None  # чому прогін зупинив ліміт: "step_limit" / "time_limit"; None — не зупиняв
    response: str | None
    history: Annotated[list[dict], operator.add]


def _format_past_steps(past_steps: list) -> str:
    result = ""
    for ps in past_steps:
        result += f"Крок: {ps['step']}\n"
        result += f"Результат: {ps['answer']}\n"
        for r in ps["results"]:
            result += f"    result_id {r['result_id']} ({r['row_count']} рядків): {r['query']}\n"
            if r["rows"] is not None:
                for row in r["rows"]:
                    result += "        " + ", ".join(f"{k}={v}" for k, v in row.items()) + "\n"

    return result


def _query_results(messages: list) -> list[dict]:
    """Успішні run_query кроку: result_id і SQL-запит з result_store, по порядку виконання."""
    found = []
    for m in messages:
        if isinstance(m, ToolMessage) and m.name == "run_query":
            envelope = json.loads(m.content)
            if envelope["status"] == "ok":
                result_id = envelope["data"]["result_id"]
                stored = result_store.load(result_id)
                row_count = len(stored["rows"])
                rows = stored["rows"] if row_count <= config.PREVIEW_ROWS else None
                found.append(
                    {
                        "result_id": result_id,
                        "query": stored["query"],
                        "row_count": row_count,
                        "rows": rows,
                    }
                )
    return found


def planner(state: PlanExecuteState, planner_llm: Runnable) -> Command[Literal["executor", "responder"]]:

    planner_prompt = PLANNER_PROMPT[config.PLANNER_PROMPT_VERSION]

    system_text = planner_prompt.format(
        tools=tools_menu(LLM_TOOLS),
        fields=schema_fields(Plan),
    )
    prompt = [SystemMessage(system_text)]
    for h in state["history"][-config.HISTORY_TURNS :]:
        prompt.append(HumanMessage(h["query"]))
        prompt.append(AIMessage(h["answer"]))

    prompt.append(HumanMessage(state["query"]))

    out = planner_llm.invoke(prompt)

    if not out.steps:
        return Command(update={"plan": []}, goto="responder")
    else:
        return Command(update={"goal": out.goal, "plan": out.steps}, goto="executor")


def executor(state: PlanExecuteState, executor_graph: Runnable) -> dict:

    step = state["plan"][0]

    task = "Потрібно виконати одну задачу з плану. Поточна ціль: " + state["goal"] + "\n"
    task += "Поточна задача: " + step + "\n"
    if state["past_steps"]:
        task += "Отримані результати попередніх кроків:\n"
        task += _format_past_steps(state["past_steps"])
    else:
        task += "До цього кроки не виконувались\n"

    start = time.perf_counter()
    out = run_agent(executor_graph, task)
    end = time.perf_counter()
    response = out["messages"][-1].content
    tools = [m.name for m in out["messages"] if isinstance(m, ToolMessage)]
    stop_reason = out["stop_reason"]
    results = _query_results(out["messages"])

    return {
        "past_steps": [
            {
                "step": step,
                "answer": response,
                "duration_s": end - start,
                "tools": tools,
                "stop_reason": stop_reason,
                "results": results,
            }
        ]
    }


def replanner(state: PlanExecuteState, replanner_llm: Runnable) -> Command[Literal["executor", "responder"]]:

    time_is_up = sum(ps["duration_s"] for ps in state["past_steps"]) >= config.MAX_TOTAL_S
    steps_are_up = len(state["past_steps"]) >= config.MAX_EXECUTED_STEPS

    # ліміт на останньому кроці плану — не зупинка: план виконано повністю (прогін t2 записав step_limit)
    if (time_is_up or steps_are_up) and not state["plan"][1:]:
        return Command(update={"plan": []}, goto="responder")

    if time_is_up:
        return Command(update={"stop_reason": "time_limit", "plan": state["plan"][1:]}, goto="responder")
    if steps_are_up:
        return Command(update={"stop_reason": "step_limit", "plan": state["plan"][1:]}, goto="responder")

    goal = state["goal"]
    previous_results = _format_past_steps(state["past_steps"])
    current_plan = "\n".join("- " + s for s in state["plan"][1:])
    replanner_prompt = REPLANNER_PROMPT[config.REPLANNER_PROMPT_VERSION]

    system_text = replanner_prompt.format(
        tools=tools_menu(LLM_TOOLS),
        fields=schema_fields(ReplanDecision),
        previous_results=previous_results,
        current_plan=current_plan,
        goal=goal,
    )
    prompt = [SystemMessage(system_text), HumanMessage(state["query"])]

    out = replanner_llm.invoke(prompt)

    if out.action == "finish":
        return Command(update={"plan": []}, goto="responder")

    if out.action == "replan" and out.updated_steps and state["replans"] < config.MAX_REPLANS:
        return Command(update={"plan": out.updated_steps, "replans": state["replans"] + 1}, goto="executor")
    else:
        rest = state["plan"][1:]
        if not rest:
            return Command(update={"plan": []}, goto="responder")
        else:
            return Command(update={"plan": rest}, goto="executor")


def _stop_info(state: PlanExecuteState) -> str:
    """Чим закінчився прогін: штатно чи лімітом, і які кроки тоді лишилися невиконаними."""
    if not state["stop_reason"]:
        return "Прогін завершено штатно."
    lines = [RUN_STOP_REASONS[state["stop_reason"]]]
    if state["plan"]:
        lines.append("Не виконано кроки:")
        lines.extend("- " + step for step in state["plan"])
    return "\n".join(lines)


def responder(state: PlanExecuteState, responder_llm: Runnable) -> dict:
    """Фінальна відповідь користувачеві на все питання, за всіма кроками разом.

    Кроків не було (planner повернув порожній план) — відповідає код, без моделі, як у ДЗ №1.
    """
    if not state["past_steps"]:
        return {
            "response": OFF_TOPIC_ANSWER,
            "history": [{"query": state["query"], "answer": OFF_TOPIC_ANSWER}],
        }

    system_text = RESPONDER_PROMPT[config.RESPONDER_PROMPT_VERSION].format(
        goal=state["goal"],
        previous_results=_format_past_steps(state["past_steps"]),
        stop_info=_stop_info(state),
    )
    answer = responder_llm.invoke([SystemMessage(system_text), HumanMessage(state["query"])])

    return {
        "response": answer.content,
        "history": [{"query": state["query"], "answer": answer.content}],
    }


def build_graph(
    planner_llm: Runnable,
    executor_graph: Runnable,
    replanner_llm: Runnable,
    responder_llm: Runnable,
    checkpointer: BaseCheckpointSaver | None = None,
) -> Runnable:
    """Граф planner → executor → replanner → responder.

    planner_llm — модель зі схемою Plan; executor_graph — ReAct-агент з ДЗ №1, що виконує один крок;
    replanner_llm — модель зі схемою ReplanDecision; responder_llm — без схеми.
    Ребер з planner і replanner немає: куди далі, кожен з них каже сам через Command.
    Усі шляхи до кінця проходять через responder: користувач завжди отримує відповідь.
    """
    builder = StateGraph(PlanExecuteState)

    # partial ховає анотацію Command від LangGraph, тож можливі переходи називаємо явно
    builder.add_node("planner", partial(planner, planner_llm=planner_llm), destinations=("executor", "responder"))
    builder.add_node("executor", partial(executor, executor_graph=executor_graph))
    builder.add_node(
        "replanner", partial(replanner, replanner_llm=replanner_llm), destinations=("executor", "responder")
    )
    builder.add_node("responder", partial(responder, responder_llm=responder_llm))

    builder.add_edge(START, "planner")
    builder.add_edge("executor", "replanner")
    builder.add_edge("responder", END)

    return builder.compile(checkpointer=checkpointer)


def new_question(query: str) -> dict:
    return {
        "query": query,
        "plan": [],
        "past_steps": None,
        "replans": 0,
        "stop_reason": None,
        "response": None,  # інакше на паузі нового питання друкується відповідь на попереднє
    }


def _print_state(values: dict, next_nodes: tuple) -> None:
    """Стан thread з бази: кроки, де зупинився прогін і відповідь."""
    if not values:
        print("По цьому thread немає даних")
        return

    print(f"query = {values['query']}")
    for n, ps in enumerate(values["past_steps"], start=1):
        stopped = f"; зупинено: {ps['stop_reason']}" if ps["stop_reason"] else ""
        print(f"{n}. {ps['step']} ({ps['duration_s']:.1f} с) tools = {ps['tools']}{stopped}")
    if next_nodes:
        print(f"next = {next_nodes} — продовжити: --resume")
    if values.get("stop_reason"):
        print(f"stopped = {values['stop_reason']}")
    if values.get("response"):
        print(f"response = {values['response']}")


def main():
    executor_graph = prepare_agent()
    planner_llm = _make_llm(config.LLM_TIMEOUT_S).with_structured_output(Plan)
    replanner_llm = _make_llm(config.LLM_TIMEOUT_S).with_structured_output(ReplanDecision)

    if len(sys.argv) < 3:
        print('Використання: plan_execute.py <thread_id> "питання" | --show | --resume')
        return

    responder_llm = _make_llm(config.LLM_TIMEOUT_S)

    config.RUNS_DIR.mkdir(exist_ok=True)

    conn = sqlite3.connect(config.CHECKPOINT_PATH, check_same_thread=False)
    checkpointer = SqliteSaver(conn)

    graph = build_graph(planner_llm, executor_graph, replanner_llm, responder_llm, checkpointer)

    thread_id = sys.argv[1]
    run_config = {"configurable": {"thread_id": thread_id}}
    arg2 = sys.argv[2]

    if arg2 == "--resume":
        snapshot = graph.get_state(run_config)
        if not snapshot.next:
            print("Продовжувати нічого: прогін завершено або потоку немає")
        else:
            graph.invoke(None, run_config)
    elif arg2 == "--show":
        pass  # лише показати стан з бази
    else:
        initial_state = new_question(arg2)
        graph.invoke(initial_state, run_config)

    snapshot = graph.get_state(run_config)
    _print_state(snapshot.values, snapshot.next)


if __name__ == "__main__":
    main()
