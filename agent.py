"""ReAct-агент на LangGraph: модель, вузли, граф і запуск.

інструменти — у tools.py
"""

import time
from functools import partial

from langchain_core.language_models import BaseChatModel
from langchain_core.messages import HumanMessage, SystemMessage
from langchain_core.runnables import Runnable
from langchain_openai import ChatOpenAI
from langgraph.checkpoint.base import BaseCheckpointSaver
from langgraph.graph import END, START, MessagesState, StateGraph
from langgraph.prebuilt import ToolNode

import config
from knowledge import search_knowledge
from prompts import SYSTEM_PROMPTS
from safety import guard
from tools import describe_stats, detect_anomalies, linear_forecast, run_query
from trajectory import save_trajectory

# ============================== Налаштування агента ==============================

LLM_TOOLS = [run_query, describe_stats, detect_anomalies, linear_forecast, search_knowledge]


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


def prepare_agent() -> Runnable:
    """Створити моделі для вузла agent і зібрати граф."""
    if config.PROMPT_VERSION not in SYSTEM_PROMPTS:
        raise PromptsError(
            f"Обрано невідомий системний промпт: {config.PROMPT_VERSION}. Є: {', '.join(SYSTEM_PROMPTS)}"
        )
    llm = _make_llm(config.LLM_TIMEOUT_S)
    llm = llm.bind_tools(LLM_TOOLS)

    graph = build_graph(llm)

    return graph


def run_agent(graph: Runnable, question: str) -> dict:
    """Один прогін на одне питання: кінцевий стан графа (messages, steps, stop_reason)."""
    initial_state = {
        "messages": [HumanMessage(question)],
        "steps": 0,
        "started_at": time.monotonic(),
        "stop_reason": None,
    }
    return graph.invoke(initial_state)


# ============================== Вузли графа ==============================


def agent(state: AgentState, llm: Runnable) -> dict:
    """Виклик моделі: системний промпт + уся історія; steps збільшується на 1."""
    system_prompt = SYSTEM_PROMPTS[config.PROMPT_VERSION]

    # системний промпт лише в запиті, в історію графа не потрапляє
    request = [SystemMessage(system_prompt)] + state["messages"]

    reply = llm.invoke(request)

    return {"messages": [reply], "steps": state["steps"] + 1}


def route(state) -> str:
    """Є виклики інструментів у останньому повідомленні — до tools, інакше — кінець."""
    return "tools" if state["messages"][-1].tool_calls else END


# ============================== Збірка графа ==============================


def build_graph(llm: Runnable, checkpointer: BaseCheckpointSaver | None = None) -> Runnable:
    """Зібрати граф: agent → guard → tools або END."""
    builder = StateGraph(AgentState)

    # граф передає вузлу лише стан, тож модель підставляємо заздалегідь через partial;
    # тести так само підставляють підроблену
    builder.add_node("agent", partial(agent, llm=llm))
    builder.add_node("guard", guard)
    builder.add_node("tools", ToolNode(LLM_TOOLS))

    builder.add_edge(START, "agent")
    builder.add_edge("agent", "guard")
    builder.add_conditional_edges("guard", route, ["tools", END])
    builder.add_edge("tools", "agent")

    return builder.compile(checkpointer=checkpointer)


# ============================== Запуск ==============================


if __name__ == "__main__":
    graph = prepare_agent()

    sample_query = "Яка виручка по місяцях за 2025 рік, у якому місяці найбільше зростання, чи є аномалії і який прогноз на наступний квартал?"
    out = run_agent(graph, sample_query)
    save_trajectory(out)

    for m in out["messages"]:
        m.pretty_print()
    print("steps =", out["steps"])
    print("stop_reason =", out["stop_reason"])
