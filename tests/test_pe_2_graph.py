"""Крок 4.2: вузли planner → executor → replanner → responder і граф з них.

Виконавець — справжній ReAct-граф з agent.py, підроблені лише моделі (FakeModel з fakes.py).
Planner і replanner у живому прогоні — моделі з with_structured_output, тож FakeModel віддає
готові Plan / ReplanDecision. Responder — звичайна модель: віддає AIMessage з текстом відповіді.

Запис кроку в past_steps (його пише executor):
    {"step": текст кроку, "answer": фінальна відповідь виконавця, "tools": назви виконаних інструментів,
     "stop_reason": чому зупинився виконавець або None, "duration_s": скільки тривав крок}
"""

from fakes import FakeModel, answer, count_query
from langchain_core.messages import AIMessage, HumanMessage
from langgraph.types import Command

import config
from agent import LLM_TOOLS
from agent import build_graph as build_agent_graph
from plan_execute import OFF_TOPIC_ANSWER, RUN_STOP_REASONS, build_graph, executor, planner, replanner, responder
from planning import Plan, ReplanDecision
from prompts import PLANNER_PROMPT, REPLANNER_PROMPT, RESPONDER_PROMPT
from safety import STOP_REASONS

QUERY = "Яка виручка по місяцях і чи є аномалії?"
FINAL = "Підсумкова відповідь"


def text(request: list) -> str:
    """Увесь текст запиту до моделі."""
    return "\n".join(message.content for message in request)


def fake_executor(*replies: AIMessage):
    """ReAct-граф з agent.py на підробленій моделі: граф і модель, щоб бачити її запити."""
    llm = FakeModel(*replies)
    return build_agent_graph(llm), llm


def decision(action: str, steps: list[str] | None = None) -> ReplanDecision:
    return ReplanDecision(reasoning="Міркування", action=action, updated_steps=steps)


def done(step: str, answer_text: str, duration_s: float = 1.0) -> dict:
    """Виконаний крок у тій формі, яку пише executor."""
    return {"step": step, "answer": answer_text, "tools": [], "stop_reason": None, "duration_s": duration_s}


def state(**overrides) -> dict:
    base = {
        "query": QUERY,
        "goal": "Мета",
        "plan": [],
        "past_steps": [],
        "replans": 0,
        "stop_reason": None,
        "response": None,
        "history": [],
    }
    return base | overrides


def run(plan: Plan, decisions: list[ReplanDecision], *step_answers: str) -> dict:
    executor_graph, _ = fake_executor(*[answer(a) for a in step_answers])
    graph = build_graph(FakeModel(plan), executor_graph, FakeModel(*decisions), FakeModel(answer(FINAL)))
    return graph.invoke(state())


# ============================== planner ==============================


class TestPlanner:
    def test_plan_goes_to_executor(self):
        llm = FakeModel(Plan(goal="Мета", steps=["крок 1", "крок 2"]))
        result = planner(state(), planner_llm=llm)

        assert isinstance(result, Command)
        assert result.goto == "executor"
        assert result.update["goal"] == "Мета"
        assert result.update["plan"] == ["крок 1", "крок 2"]

    def test_empty_plan_goes_to_responder(self):
        result = planner(state(), planner_llm=FakeModel(Plan(goal="Не про продажі", steps=[])))

        assert result.goto == "responder"
        assert result.update["plan"] == []

    def test_request_has_question_and_tools(self):
        """Планувальник інструменти не викликає, але має знати, що вони вміють."""
        llm = FakeModel(Plan(goal="Мета", steps=["крок"]))
        planner(state(), planner_llm=llm)

        request = llm.requests[0]
        assert isinstance(request[-1], HumanMessage) and request[-1].content == QUERY
        assert all(tool.name in text(request) for tool in LLM_TOOLS)

    def test_request_has_previous_turns(self):
        """Попередні питання цього thread — у запиті як пари питання/відповідь, лише останні HISTORY_TURNS."""
        history = [{"query": f"питання {n}", "answer": f"відповідь {n}"} for n in range(1, 6)]
        llm = FakeModel(Plan(goal="Мета", steps=["крок"]))
        planner(state(history=history), planner_llm=llm)

        request = text(llm.requests[0])
        kept = history[-config.HISTORY_TURNS :]
        assert all(turn["query"] in request and turn["answer"] in request for turn in kept)
        assert "питання 1" not in request


# ============================== executor ==============================


class TestExecutor:
    def test_records_the_step(self):
        executor_graph, _ = fake_executor(answer("Виручка за рік — 70 млн грн"))
        result = executor(state(plan=["Отримати виручку", "Наступний крок"]), executor_graph=executor_graph)

        [entry] = result["past_steps"]
        assert entry["step"] == "Отримати виручку"
        assert entry["answer"] == "Виручка за рік — 70 млн грн"
        assert entry["tools"] == []
        assert entry["stop_reason"] is None
        assert entry["duration_s"] >= 0

    def test_task_has_goal_step_and_previous_results(self):
        """Виконавець кожного кроку стартує з чистої історії: усе потрібне — в тексті задачі."""
        executor_graph, llm = fake_executor(answer("готово"))
        executor(
            state(goal="Помісячна виручка", plan=["Знайти аномалії"], past_steps=[done("Отримати дані", "r_abc")]),
            executor_graph=executor_graph,
        )

        task = text(llm.requests[0])
        assert "Помісячна виручка" in task
        assert "Знайти аномалії" in task
        assert "Отримати дані" in task and "r_abc" in task

    def test_answer_is_the_last_message_after_tools(self):
        """Відповідь кроку — останнє повідомлення виконавця, а не перше: перед ним були виклики інструментів."""
        executor_graph, _ = fake_executor(count_query("call_1"), answer("4002 рядки"))
        result = executor(state(plan=["Порахувати рядки"]), executor_graph=executor_graph)

        assert result["past_steps"][0]["answer"] == "4002 рядки"

    def test_records_all_executed_tools(self):
        """Усі інструменти за весь крок, по порядку — а не лише з першої відповіді моделі."""
        executor_graph, _ = fake_executor(
            count_query("call_1"),
            count_query("call_2", "category = 'ноутбуки'"),
            answer("4002 рядки, з них 752 ноутбуки"),
        )
        result = executor(state(plan=["Порахувати рядки"]), executor_graph=executor_graph)

        assert result["past_steps"][0]["tools"] == ["run_query", "run_query"]

    def test_records_executor_stop(self):
        """Виконавець зупинився запобіжником — крок записано з причиною, а не втрачено."""
        executor_graph, _ = fake_executor(count_query("call_1"), count_query("call_2"))
        result = executor(state(plan=["Порахувати рядки"]), executor_graph=executor_graph)

        entry = result["past_steps"][0]
        assert entry["stop_reason"] == "loop"
        assert entry["tools"] == ["run_query"], "повтор не виконується: у tools — лише те, що справді виконалось"
        assert entry["answer"] == STOP_REASONS["loop"], "відповідь кроку — повідомлення запобіжника"


# ============================== replanner ==============================


class TestReplanner:
    def test_continue(self):
        result = replanner(
            state(plan=["крок 1", "крок 2"], past_steps=[done("крок 1", "a")]),
            replanner_llm=FakeModel(decision("continue")),
        )
        assert result.goto == "executor"
        assert result.update["plan"] == ["крок 2"]

    def test_continue_after_last_step(self):
        result = replanner(
            state(plan=["крок 1"], past_steps=[done("крок 1", "a")]), replanner_llm=FakeModel(decision("continue"))
        )
        assert result.goto == "responder"
        assert result.update["plan"] == []

    def test_finish(self):
        result = replanner(
            state(plan=["крок 1", "крок 2"], past_steps=[done("крок 1", "a")]),
            replanner_llm=FakeModel(decision("finish")),
        )
        assert result.goto == "responder"
        assert result.update["plan"] == []

    def test_replan(self):
        result = replanner(
            state(plan=["крок 1", "крок 2"], past_steps=[done("крок 1", "a")]),
            replanner_llm=FakeModel(decision("replan", ["новий крок"])),
        )
        assert result.goto == "executor"
        assert result.update["plan"] == ["новий крок"]
        assert result.update["replans"] == 1

    def test_replan_without_steps_is_continue(self):
        result = replanner(
            state(plan=["крок 1", "крок 2"], past_steps=[done("крок 1", "a")]),
            replanner_llm=FakeModel(decision("replan", None)),
        )
        assert result.update["plan"] == ["крок 2"]

    def test_replan_limit(self):
        """Після MAX_REPLANS змін план більше не змінюється: інакше replanner міг би крутити план безкінечно."""
        result = replanner(
            state(plan=["крок 1", "крок 2"], past_steps=[done("крок 1", "a")], replans=config.MAX_REPLANS),
            replanner_llm=FakeModel(decision("replan", ["новий крок"])),
        )
        assert result.update["plan"] == ["крок 2"]

    def test_request_has_goal_results_and_remaining_steps(self):
        llm = FakeModel(decision("continue"))
        replanner(
            state(goal="Помісячна виручка", plan=["крок 1", "крок 2"], past_steps=[done("крок 1", "виручка 70 млн")]),
            replanner_llm=llm,
        )
        request = text(llm.requests[0])
        assert "Помісячна виручка" in request
        assert "виручка 70 млн" in request
        assert "крок 2" in request


class TestReplannerLimits:
    def test_step_limit(self, monkeypatch):
        monkeypatch.setattr(config, "MAX_EXECUTED_STEPS", 2)
        llm = FakeModel()  # модель не має викликатися: зупиняє код
        result = replanner(
            state(plan=["крок 2", "крок 3"], past_steps=[done("крок 1", "a"), done("крок 2", "b")]), replanner_llm=llm
        )
        assert result.goto == "responder"
        assert result.update["stop_reason"] == "step_limit"
        assert result.update["plan"] == ["крок 3"], "невиконані кроки лишаються в плані — responder їх назве"
        assert llm.calls == 0

    def test_time_limit_is_the_sum_of_steps(self, monkeypatch):
        monkeypatch.setattr(config, "MAX_TOTAL_S", 100)
        llm = FakeModel()
        steps = [done("крок 1", "a", duration_s=60), done("крок 2", "b", duration_s=50)]
        result = replanner(state(plan=["крок 2", "крок 3"], past_steps=steps), replanner_llm=llm)

        assert result.update["stop_reason"] == "time_limit"
        assert llm.calls == 0

    def test_below_limits_asks_the_model(self):
        llm = FakeModel(decision("continue"))
        replanner(state(plan=["крок 1", "крок 2"], past_steps=[done("крок 1", "a")]), replanner_llm=llm)
        assert llm.calls == 1


# ============================== responder ==============================


class TestResponder:
    def test_answer_and_history(self):
        result = responder(state(past_steps=[done("крок 1", "a")]), responder_llm=FakeModel(answer(FINAL)))

        assert result["response"] == FINAL
        assert result["history"] == [{"query": QUERY, "answer": FINAL}]

    def test_request_has_question_and_step_results(self):
        llm = FakeModel(answer(FINAL))
        responder(state(past_steps=[done("Отримати виручку", "виручка 70 млн")]), responder_llm=llm)

        request = text(llm.requests[0])
        assert QUERY in request
        assert "виручка 70 млн" in request

    def test_stopped_run_says_what_was_not_done(self):
        llm = FakeModel(answer(FINAL))
        responder(
            state(past_steps=[done("крок 1", "a")], plan=["Перевірити дублі"], stop_reason="step_limit"),
            responder_llm=llm,
        )
        request = text(llm.requests[0])
        assert RUN_STOP_REASONS["step_limit"] in request
        assert "Перевірити дублі" in request

    def test_empty_plan_answers_without_model(self):
        llm = FakeModel()
        result = responder(state(), responder_llm=llm)

        assert result["response"] == OFF_TOPIC_ANSWER
        assert llm.calls == 0


# ============================== Граф ==============================


def test_graph_runs_the_plan():
    plan = Plan(goal="Мета", steps=["крок 1", "крок 2"])
    result = run(plan, [decision("continue"), decision("continue")], "відповідь 1", "відповідь 2")

    assert [s["step"] for s in result["past_steps"]] == ["крок 1", "крок 2"]
    assert [s["answer"] for s in result["past_steps"]] == ["відповідь 1", "відповідь 2"]
    assert result["plan"] == []
    assert result["stop_reason"] is None
    assert result["response"] == FINAL


def test_graph_replan():
    plan = Plan(goal="Мета", steps=["крок 1", "крок 2"])
    result = run(plan, [decision("replan", ["новий крок"]), decision("continue")], "відповідь 1", "відповідь 2")

    assert [s["step"] for s in result["past_steps"]] == ["крок 1", "новий крок"]
    assert result["replans"] == 1


def test_graph_finish():
    plan = Plan(goal="Мета", steps=["крок 1", "крок 2"])
    result = run(plan, [decision("finish")], "відповідь 1")

    assert [s["step"] for s in result["past_steps"]] == ["крок 1"]


def test_graph_step_limit(monkeypatch):
    monkeypatch.setattr(config, "MAX_EXECUTED_STEPS", 1)
    plan = Plan(goal="Мета", steps=["крок 1", "крок 2"])
    result = run(plan, [], "відповідь 1")

    assert [s["step"] for s in result["past_steps"]] == ["крок 1"]
    assert result["stop_reason"] == "step_limit"
    assert result["response"] == FINAL


def test_graph_empty_plan():
    result = run(Plan(goal="Не про продажі", steps=[]), [])

    assert result["past_steps"] == []
    assert result["response"] == OFF_TOPIC_ANSWER


def test_graph_edges():
    """Переходи через Command теж мають бути на схемі графа."""
    graph = build_graph(FakeModel(), fake_executor()[0], FakeModel(), FakeModel()).get_graph()
    edges = {(edge.source, edge.target) for edge in graph.edges}

    assert edges == {
        ("__start__", "planner"),
        ("planner", "executor"),
        ("planner", "responder"),
        ("executor", "replanner"),
        ("replanner", "executor"),
        ("replanner", "responder"),
        ("responder", "__end__"),
    }


def test_step_limit_fits_langgraph_recursion_limit():
    """planner + MAX_EXECUTED_STEPS × (executor + replanner) + responder — нижче межі LangGraph (25)."""
    assert 1 + 2 * config.MAX_EXECUTED_STEPS + 1 < 25


# ============================== Промпти ==============================


class TestPrompts:
    def test_prompts_are_about_sales(self):
        """Промпти з ДЗ2 переписано під аналіз продажів: від домену ДЗ2 (автозапуск, драйвери) нічого не лишилося."""
        for prompts, version in (
            (PLANNER_PROMPT, config.PLANNER_PROMPT_VERSION),
            (REPLANNER_PROMPT, config.REPLANNER_PROMPT_VERSION),
            (RESPONDER_PROMPT, config.RESPONDER_PROMPT_VERSION),
        ):
            prompt = prompts[version].lower()
            assert "автозапуск" not in prompt and "драйвер" not in prompt
            assert "продаж" in prompt

    def test_planner_plans_a_data_quality_check(self):
        """Головна різниця з ReAct: перевірка якості даних — окремий крок плану, його не пропустиш."""
        assert "якост" in PLANNER_PROMPT[config.PLANNER_PROMPT_VERSION].lower()

    def test_off_topic_answer_is_about_sales(self):
        assert "продаж" in OFF_TOPIC_ANSWER.lower()
