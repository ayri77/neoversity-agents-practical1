"""Схеми обох графів у Mermaid: graph.get_graph().draw_mermaid() → docs/graphs.md.

Моделі графу для схеми не потрібні: build_graph лише запам'ятовує їх для вузлів, тож замість них — None.
Ключ OpenAI і мережа не потрібні. Запуск: uv run python scripts/draw_graphs.py
"""

import sys
from pathlib import Path

from langgraph.checkpoint.memory import InMemorySaver

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import agent
import plan_execute

OUTPUT = ROOT / "docs" / "graphs.md"


def main() -> None:
    # ReAct з HITL: пауза перед write_tools потребує checkpointer
    react = agent.build_graph(None, checkpointer=InMemorySaver(), allow_writes=True)
    # P&E: виконавець — той самий ReAct-граф, але без видалення
    pe = plan_execute.build_graph(None, agent.build_graph(None), None, None)

    text = (
        "# Схеми графів\n\n"
        "Згенеровано `scripts/draw_graphs.py` через `graph.get_graph().draw_mermaid()`.\n\n"
        "## ReAct-агент з підтвердженням видалення\n\n"
        f"```mermaid\n{react.get_graph().draw_mermaid()}```\n\n"
        "## Plan-and-Execute\n\n"
        f"```mermaid\n{pe.get_graph().draw_mermaid()}```\n"
    )
    OUTPUT.parent.mkdir(exist_ok=True)
    OUTPUT.write_text(text, encoding="utf-8")
    print(f"Записано: {OUTPUT}")


if __name__ == "__main__":
    main()
