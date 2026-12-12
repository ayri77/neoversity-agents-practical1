"""ReAct-агент на LangGraph: модель, вузли, граф і запуск.

інструменти — у tools.py
"""

import json
import sqlite3
import sys
import time
from functools import partial

from langchain_core.language_models import BaseChatModel
from langchain_core.messages import HumanMessage, SystemMessage, ToolMessage
from langchain_core.runnables import Runnable
from langchain_openai import ChatOpenAI
from langgraph.checkpoint.base import BaseCheckpointSaver
from langgraph.checkpoint.sqlite import SqliteSaver
from langgraph.graph import END, START, MessagesState, StateGraph
from langgraph.prebuilt import ToolNode

import config
from knowledge import search_knowledge
from prompts import SYSTEM_PROMPTS
from safety import guard
from tools import _error, delete_records, describe_stats, detect_anomalies, linear_forecast, run_query
from trajectory import save_trajectory

# ============================== Налаштування агента ==============================

LLM_TOOLS = [run_query, describe_stats, detect_anomalies, linear_forecast, search_knowledge]
WRITE_TOOLS = [delete_records]
WRITE_TOOL_NAMES = {t.name for t in WRITE_TOOLS}
# Відмова людини на паузі HITL. Кожне речення закриває те, що модель робила в живих прогонах:
# «відхилено людиною» — відправила користувача «до адміністратора»; «відхилив користувач» — попросила
# його «підтвердити дію», ніби рішення ще немає.
REJECTED = (
    "Користувач, з яким ти розмовляєш, натиснув «Відхилити»: він не хоче видаляти ці рядки. "
    "Дані не змінено. Це остаточне рішення — не повторюй цей виклик і не проси підтвердження ще раз."
)

# ============================== Стан графа ==============================


class AgentState(MessagesState):
    """Стан графа: історія повідомлень (з MessagesState) і дані для захисту."""

    started_at: float
    steps: int
    stop_reason: str | None


# ============================== Модель ==============================


class PromptsError(Exception):
    """Номера промпту з config.py немає в prompts.py."""


def _make_llm(timeout: int) -> BaseChatModel:
    """Модель за налаштуваннями config; timeout — межа одного запиту в секундах."""
    llm = ChatOpenAI(model=config.LLM_MODEL, temperature=config.LLM_TEMPERATURE, timeout=timeout)

    return llm


def prepare_agent(checkpointer: BaseCheckpointSaver | None = None, allow_writes: bool = False) -> Runnable:
    """Створити моделі для вузла agent і зібрати граф."""
    if config.PROMPT_VERSION not in SYSTEM_PROMPTS:
        raise PromptsError(
            f"Обрано невідомий системний промпт: {config.PROMPT_VERSION}. Є: {', '.join(SYSTEM_PROMPTS)}"
        )
    llm = _make_llm(config.LLM_TIMEOUT_S)
    tools = LLM_TOOLS + WRITE_TOOLS if allow_writes else LLM_TOOLS
    llm = llm.bind_tools(tools)

    graph = build_graph(llm, checkpointer, allow_writes)

    return graph


def run_agent(graph: Runnable, question: str, thread_config=None) -> dict:
    """Один прогін на одне питання: кінцевий стан графа (messages, steps, stop_reason)."""
    initial_state = {
        "messages": [HumanMessage(question)],
        "steps": 0,
        "started_at": time.monotonic(),
        "stop_reason": None,
    }
    return graph.invoke(initial_state, thread_config)


# ============================== Вузли графа ==============================


def agent(state: AgentState, llm: Runnable) -> dict:
    """Виклик моделі: системний промпт + уся історія; steps збільшується на 1."""
    system_prompt = SYSTEM_PROMPTS[config.PROMPT_VERSION]

    # системний промпт лише в запиті, в історію графа не потрапляє
    request = [SystemMessage(system_prompt)] + state["messages"]

    reply = llm.invoke(request)

    return {"messages": [reply], "steps": state["steps"] + 1}


def route(state, allow_writes: bool = False) -> str:
    """Є виклики інструментів у останньому повідомленні — до write_tools/tools, інакше — кінець."""
    tool_calls = state["messages"][-1].tool_calls
    if not tool_calls:
        return END

    if allow_writes:
        for call in tool_calls:
            if call["name"] in WRITE_TOOL_NAMES:
                return "write_tools"
    return "tools"


# ============================== Збірка графа ==============================


def build_graph(llm: Runnable, checkpointer: BaseCheckpointSaver | None = None, allow_writes: bool = False) -> Runnable:
    """Зібрати граф: agent → guard → tools/write_tools або END. Продовження після паузи"""

    if allow_writes and checkpointer is None:
        raise ValueError("При використанні інструментів зміни даних, checkpoiner обов'язковий")

    builder = StateGraph(AgentState)

    # граф передає вузлу лише стан, тож модель підставляємо заздалегідь через partial;
    # тести так само підставляють підроблену
    builder.add_node("agent", partial(agent, llm=llm))
    builder.add_node("guard", guard)
    builder.add_node("tools", ToolNode(LLM_TOOLS))
    if allow_writes:
        builder.add_node("write_tools", ToolNode(LLM_TOOLS + WRITE_TOOLS))

    builder.add_edge(START, "agent")
    builder.add_edge("agent", "guard")
    if allow_writes:
        builder.add_conditional_edges("guard", partial(route, allow_writes=allow_writes), ["tools", "write_tools", END])
        builder.add_edge("write_tools", "agent")
    else:
        builder.add_conditional_edges("guard", partial(route, allow_writes=allow_writes), ["tools", END])
    builder.add_edge("tools", "agent")

    return builder.compile(
        checkpointer=checkpointer,
        interrupt_before=["write_tools"] if allow_writes else None,
    )


# ============================== Підтвердження людини (HITL) ==============================


def resume(graph: Runnable, thread_config, approved: bool) -> dict:
    """Продовжити прогін після паузи перед write_tools: approved — виконати, інакше — ToolMessage з відмовою на кожен виклик"""
    snapshot = graph.get_state(thread_config)
    if snapshot.next != ("write_tools",):
        raise ValueError(f"Немає паузи перед видаленням у потоці {thread_config['configurable']['thread_id']}")
    if not approved:
        messages = snapshot.values["messages"]
        calls = messages[-1].tool_calls
        update_messages = []
        for call in calls:
            update_messages.append(ToolMessage(_error(REJECTED), tool_call_id=call["id"], name=call["name"]))
        graph.update_state(thread_config, {"messages": update_messages}, as_node="write_tools")

    return graph.invoke(None, thread_config)


def preview_deletion(table: str, where_clause: str) -> dict:
    """Що побачить людина на паузі: скільки рядків і яку виручку позначить ця умова. Рахує через run_query, нічого не змінює; хибна умова → {"error": ...}"""
    found = {}
    for key, aggregation in (("rows", "COUNT(*)"), ("revenue", "SUM(revenue)")):
        envelope = json.loads(
            run_query.invoke({"table": table, "columns": [], "aggregation": aggregation, "where_clause": where_clause})
        )
        if envelope["status"] == "error":
            return {"error": envelope["error"]}
        found[key] = envelope["data"]["rows"][0]["value"] or 0

    return found


# ============================== Запуск ==============================


def main():

    if len(sys.argv) < 3:
        print('Використання: agent.py <thread_id> "питання" | --approve | --reject')
        return

    config.RUNS_DIR.mkdir(exist_ok=True)
    conn = sqlite3.connect(config.AGENT_CHECKPOINT_PATH, check_same_thread=False)
    checkpointer = SqliteSaver(conn)

    graph = prepare_agent(checkpointer, allow_writes=True)

    thread_id = sys.argv[1]
    run_config = {"configurable": {"thread_id": thread_id}}
    arg2 = sys.argv[2]

    if arg2 in ("--approve", "--reject"):
        try:
            resume(graph, run_config, approved=(arg2 == "--approve"))
        except ValueError as e:
            print(e)
            conn.close()
            return
    else:
        run_agent(graph, arg2, run_config)

    snapshot = graph.get_state(run_config)
    if snapshot.next == ("write_tools",):
        print("⏸ Чекає підтвердження")
        print("Використовуй agent.py <thread_id> --approve | --reject")
        for call in snapshot.values["messages"][-1].tool_calls:
            print(f"  {call['name']}: {call['args']}")
            if call["name"] == "delete_records":
                preview = preview_deletion(call["args"]["table"], call["args"]["where_clause"])
                if "error" in preview:
                    print(f"    умова з помилкою: {preview['error']}")
                else:
                    print(f"    буде позначено: {preview['rows']} рядків, виручка {preview['revenue']:,.0f} грн")
    else:
        for m in snapshot.values["messages"]:
            m.pretty_print()
        print("steps =", snapshot.values["steps"])
        print("stop_reason =", snapshot.values["stop_reason"])
        save_trajectory(snapshot.values)

    conn.close()


if __name__ == "__main__":
    main()
