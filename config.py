"""Шляхи і константи проєкту.

Модулі читають їх як config.X у момент виклику, а не через from config import X:
тоді тести можуть підмінити шлях через monkeypatch.
"""

from pathlib import Path

ROOT = Path(__file__).resolve().parent

DATA_DIR = ROOT / "data"
SALES_CSV = DATA_DIR / "sales_2025.csv"

# усе, що агент створює під час роботи; тека в .gitignore
RUNS_DIR = ROOT / "runs"
RESULTS_DIR = RUNS_DIR / "results"
# оверлей видалень: вихідний CSV ніколи не змінюється, видалені рядки лише позначаються тут
DELETIONS_PATH = RUNS_DIR / "deletions.json"

# Єдина таблиця. row_id — номер рядка в CSV (з 1), month — 'YYYY-MM' з дати; обидві додає завантажувач.
# row_id потрібен, бо order_id не унікальний: у даних є дублі замовлень.
TABLES: dict[str, list[str]] = {
    "sales": [
        "row_id",
        "order_id",
        "date",
        "month",
        "region",
        "category",
        "channel",
        "customer",
        "quantity",
        "unit_price",
        "revenue",
    ],
}
NUMERIC_COLUMNS = {"row_id", "quantity", "unit_price", "revenue"}
# Дати зберігаються як текст у форматі ISO ('2025-03-21', '2025-03'): такий текст упорядковується
# так само, як дати, тому MIN/MAX по ньому дають найранішу й найпізнішу дату.
DATE_COLUMNS = {"date", "month"}
# Усі значення колонок-довідників. Порівняння тексту в SQLite точне: 'Ноутбуки' ≠ 'ноутбуки', а COLLATE
# NOCASE кирилиці не знає. Прогін P&E t2 написав category = 'Ноутбуки', умова ні з чим не збіглася,
# і помилки в ціні мовчки лишилися в «очищених» даних. Тож where_clause із чужим значенням відхиляється.
COLUMN_VALUES: dict[str, list[str]] = {
    "region": ["Дніпро", "Київ", "Львів", "Одеса", "Харків"],
    "category": ["аксесуари", "навушники", "ноутбуки", "смартфони"],
    "channel": ["offline", "online"],
}

# скільки рядків результату run_query показує моделі; повний результат лежить під result_id
PREVIEW_ROWS = 20

# --- Агент ------------------------------------------------------------------------------------------

LLM_MODEL = "gpt-4.1"  # OpenAI; ключ — у .env (OPENAI_API_KEY), запуск: uv run --env-file .env ...
LLM_TEMPERATURE = 0  # аналітика: ті самі дані — та сама відповідь
LLM_TIMEOUT_S = 60  # межа одного запиту до моделі

PROMPT_VERSION = "2"
PLANNER_PROMPT_VERSION = "1"
REPLANNER_PROMPT_VERSION = "1"
RESPONDER_PROMPT_VERSION = "2"

# Захист ReAct-циклу (вимоги завдання)
MAX_STEPS = 10  # скільки разів за прогін можна викликати модель
AGENT_TIMEOUT_S = 120  # скільки секунд може тривати весь прогін

# траєкторія останнього прогону — здається разом із рішенням
TRAJECTORY_PATH = ROOT / "trajectory.json"

# --- Plan-and-Execute ------------------------------------------------------------------------------

# кожен крок плану виконує ReAct-агент зі своїми MAX_STEPS і AGENT_TIMEOUT_S; ці межі — на весь прогін
MAX_EXECUTED_STEPS = 8  # 1 + 8 × 2 + 1 = 18 переходів графа, нижче recursion_limit LangGraph (25)
MAX_REPLANS = 3  # скільки разів replanner може змінити план; далі — лише continue або finish
MAX_TOTAL_S = 600  # сума часу виконавця на всіх кроках; planner і replanner сюди не входять
HISTORY_TURNS = 3  # скільки попередніх питань цього thread бачить planner

# стан прогонів P&E (SqliteSaver): thread_id → кроки, план, відповідь; переживає перезапуск
CHECKPOINT_PATH = RUNS_DIR / "checkpoints.sqlite"
# стан ReAct-агента з видаленням (HITL): пауза перед write_tools чекає рішення людини тут.
# Окремий файл: thread_id не перетинаються з P&E, де в потоці лежить стан іншого графа
AGENT_CHECKPOINT_PATH = RUNS_DIR / "agent_checkpoints.sqlite"

# --- База знань (RAG) -------------------------------------------------------------------------------

KNOWLEDGE_DIR = DATA_DIR / "knowledge"  # документи *.md: перший рядок "# Заголовок", далі текст
CHROMA_PATH = ROOT / "chroma_db"  # індекс на диску; тека в .gitignore
KNOWLEDGE_COLLECTION = "knowledge"
EMBEDDING_MODEL = "text-embedding-3-small"  # OpenAI, той самий ключ OPENAI_API_KEY
KNOWLEDGE_TOP_K = 3  # скільки фрагментів повертає пошук
CHUNK_MAX_WORDS = 300  # документи короткі (до ~250 слів): кожен — один фрагмент
CHUNK_OVERLAP_WORDS = 0
