"""Схеми обох графів у Mermaid: graph.get_graph().draw_mermaid() → docs/graphs.md.

Моделі графу для схеми не потрібні: build_graph лише запам'ятовує їх для вузлів, тож замість них — None.
Ключ OpenAI і мережа не потрібні. Запуск: uv run python scripts/draw_graphs.py
"""

import sys
from pathlib import Path

from langchain_core.runnables.graph import NodeStyles
from langgraph.checkpoint.memory import InMemorySaver

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import agent
import plan_execute

OUTPUT = ROOT / "docs" / "graphs.md"

# Стандартні кольори LangGraph задають лише світлу заливку, а колір тексту бере тема. У темній темі
# GitHub текст світлий, і на світлій заливці підписи вузлів не читаються — тож текст явно темний.
STYLES = NodeStyles(
    default="fill:#f2f0ff,color:#1f1f1f,line-height:1.2",
    first="fill:#ffffff,color:#1f1f1f",
    last="fill:#bfb6fc,color:#1f1f1f",
)


def main() -> None:
    # ReAct з HITL: пауза перед write_tools потребує checkpointer
    react = agent.build_graph(None, checkpointer=InMemorySaver(), allow_writes=True)
    # P&E: виконавець — той самий ReAct-граф, але без видалення
    pe = plan_execute.build_graph(None, agent.build_graph(None), None, None)

    text = (
        "# Схеми графів\n\n"
        "Згенеровано `scripts/draw_graphs.py` через `graph.get_graph().draw_mermaid()`.\n\n"
        "## ReAct-агент з підтвердженням видалення\n\n"
        f"```mermaid\n{react.get_graph().draw_mermaid(node_colors=STYLES)}```\n\n"
        "## Plan-and-Execute\n\n"
        f"```mermaid\n{pe.get_graph().draw_mermaid(node_colors=STYLES)}```\n"
    )
    OUTPUT.parent.mkdir(exist_ok=True)
    OUTPUT.write_text(text, encoding="utf-8")
    print(f"Записано: {OUTPUT}")


if __name__ == "__main__":
    main()
