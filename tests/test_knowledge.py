"""Крок 3: база знань — документи, індекс у ChromaDB, пошук і інструмент search_knowledge.

Що має бути в knowledge.py (як у ДЗ2, з трьома змінами):
- chunk_document, load_documents, index_documents, search — як були;
- embedding_function() → OpenAIEmbeddingFunction з моделлю config.EMBEDDING_MODEL і ключем з OPENAI_API_KEY;
- get_collection() → колекція на диску в config.CHROMA_PATH (шлях читається в момент виклику);
  порожня колекція одразу індексується з load_documents();
- search_knowledge(query) — інструмент агента, відповідь у конверті:
  {"status": "ok", "data": {"query": ..., "results": [{"source", "title", "text", "distance"}, ...]}}
  або {"status": "error", "error": ...}, якщо база недоступна (немає ключа, мережі тощо).

Ембединги тут підроблені (WordHashEmbedding): без OpenAI і без мережі. Вони «бачать» лише спільні
слова, тож якість пошуку за змістом не перевіряється — лише те, що код правильно кладе документи,
шукає і розбирає відповідь.
"""

import hashlib
import importlib
import json
import uuid

import chromadb
import pytest
from chromadb import Documents, EmbeddingFunction, Embeddings

import config

TITLE = "Заголовок"


class WordHashEmbedding(EmbeddingFunction):
    """Підроблені ембединги: слово → номер «кошика», вектор = скільки слів у кожному кошику."""

    def __init__(self) -> None:
        pass

    @staticmethod
    def name() -> str:
        return "word-hash-test"

    def get_config(self) -> dict:
        return {}

    @staticmethod
    def build_from_config(config: dict) -> "WordHashEmbedding":
        return WordHashEmbedding()

    def __call__(self, input: Documents) -> Embeddings:
        vectors = []
        for text in input:
            vector = [0.0] * 256
            for word in text.lower().split():
                vector[int(hashlib.md5(word.encode()).hexdigest(), 16) % 256] += 1.0
            vectors.append(vector)
        return vectors


@pytest.fixture
def kn():
    # імпорт у тесті: поки knowledge.py немає або він неповний, падають лише ці тести
    return importlib.import_module("knowledge")


@pytest.fixture
def collection():
    # EphemeralClient спільний на процес, тож кожному тесту — колекція з унікальною назвою
    client = chromadb.EphemeralClient()
    return client.get_or_create_collection(
        name=f"test-{uuid.uuid4().hex}", embedding_function=WordHashEmbedding(), metadata={"hnsw:space": "cosine"}
    )


def paragraph(n: int, words: int = 4) -> str:
    return " ".join(f"абзац{n}слово{i}" for i in range(1, words + 1))


DOC_A = {"source": "a", "title": TITLE, "text": paragraph(1)}
DOC_B = {"source": "b", "title": TITLE, "text": paragraph(2)}
LONG = {"source": "long", "title": TITLE, "text": "\n\n".join(paragraph(n) for n in (1, 2, 3))}


def stored(collection) -> dict:
    got = collection.get()
    return dict(zip(got["ids"], got["metadatas"]))


# ============================== Документи й чанкінг ==============================


class TestDocuments:
    def test_load_documents(self, kn, tmp_path):
        """source — назва файлу без .md, title — перший рядок без "# ", text — решта; не-.md пропускаються."""
        (tmp_path / "b-second.md").write_text("# Другий\n\nТекст другого.\n", encoding="utf-8")
        (tmp_path / "a-first.md").write_text("# Перший\n\nАбзац один.\n\nАбзац два.\n", encoding="utf-8")
        (tmp_path / "notes.txt").write_text("не документ", encoding="utf-8")

        assert kn.load_documents(tmp_path) == [
            {"source": "a-first", "title": "Перший", "text": "Абзац один.\n\nАбзац два."},
            {"source": "b-second", "title": "Другий", "text": "Текст другого."},
        ]

    def test_short_document_is_one_chunk_with_title(self, kn):
        assert kn.chunk_document(TITLE, paragraph(1), max_words=10) == [f"{TITLE}\n\n{paragraph(1)}"]

    def test_long_document_is_split_within_the_limit(self, kn):
        chunks = kn.chunk_document(TITLE, LONG["text"], max_words=4)
        assert len(chunks) == 3
        assert all(c.startswith(TITLE + "\n\n") for c in chunks)
        assert all(len(c[len(TITLE) + 2 :].split()) <= 4 for c in chunks)

    def test_knowledge_base(self, kn):
        """Справжня база: щонайменше 8 документів, у кожного заголовок і текст, кожен влазить в один фрагмент."""
        documents = kn.load_documents(config.KNOWLEDGE_DIR)
        assert len(documents) >= 8
        for d in documents:
            assert d["title"] and d["text"]
            assert len(kn.chunk_document(d["title"], d["text"], config.CHUNK_MAX_WORDS)) == 1, d["source"]


# ============================== Індекс і пошук ==============================


class TestIndex:
    def test_index_documents(self, kn, collection):
        assert kn.index_documents(collection, [DOC_A, DOC_B]) == 2
        assert stored(collection) == {
            "a#0": {"source": "a", "title": TITLE, "chunk": 0, "chunks": 1},
            "b#0": {"source": "b", "title": TITLE, "chunk": 0, "chunks": 1},
        }

    def test_reindex_no_duplicates(self, kn, collection):
        kn.index_documents(collection, [DOC_A, DOC_B])
        kn.index_documents(collection, [DOC_A, DOC_B])
        assert collection.count() == 2

    def test_reindex_removes_stale_chunks(self, kn, collection):
        """Документ скоротився з 3 фрагментів до 1: старі мають зникнути, а не знаходитися пошуком."""
        kn.index_documents(collection, [LONG], max_words=4)
        kn.index_documents(collection, [LONG], max_words=300)
        assert list(stored(collection)) == ["long#0"]


class TestSearch:
    def test_finds_the_document(self, kn, collection):
        kn.index_documents(collection, [DOC_A, DOC_B])
        results = kn.search(collection, paragraph(2), k=2)
        assert results[0]["source"] == "b"
        assert set(results[0]) == {"source", "title", "text", "distance"}

    def test_sorted_and_limited(self, kn, collection):
        kn.index_documents(collection, [DOC_A, DOC_B, LONG], max_words=4)
        results = kn.search(collection, paragraph(1), k=3)
        distances = [r["distance"] for r in results]
        assert len(results) == 3 and distances == sorted(distances)
        assert len(kn.search(collection, paragraph(1), k=1)) == 1

    def test_empty_collection(self, kn, collection):
        assert kn.search(collection, paragraph(1), k=3) == []

    @pytest.mark.parametrize(
        ("query", "expected"),
        [
            ("Black Friday Чорна п'ятниця акційний тиждень листопада", "04-events-calendar-2025"),
            ("z-score IQR міжквартильний розмах методи викиди квартилі", "07-anomaly-methods"),
            ("видалення delete_records підтвердження людини журнал", "10-data-deletion-policy"),
        ],
    )
    def test_real_base_finds_documents_by_their_words(self, kn, collection, query, expected):
        """Перевірка проводки на справжніх документах: запит зі словами документа знаходить саме його."""
        kn.index_documents(collection, kn.load_documents(config.KNOWLEDGE_DIR))
        assert kn.search(collection, query, k=1)[0]["source"] == expected


# ============================== Колекція на диску ==============================


class TestCollection:
    def test_embeddings_are_openai_with_the_project_key(self, kn, monkeypatch):
        """Ключ — той самий OPENAI_API_KEY, що в моделі. За замовчуванням Chroma шукала б CHROMA_OPENAI_API_KEY."""
        monkeypatch.setenv("OPENAI_API_KEY", "sk-test")  # створення функції мережу не викликає
        function = kn.embedding_function()
        assert function.name() == "openai"
        assert function.get_config()["model_name"] == config.EMBEDDING_MODEL
        assert function.get_config()["api_key_env_var"] == "OPENAI_API_KEY"

    def test_empty_collection_is_indexed_once(self, kn, monkeypatch):
        monkeypatch.setattr(kn, "embedding_function", WordHashEmbedding)
        documents = len(kn.load_documents(config.KNOWLEDGE_DIR))

        assert kn.get_collection().count() == documents
        assert kn.get_collection().count() == documents, "повторний виклик не дублює фрагменти"
        assert (config.CHROMA_PATH).exists(), "індекс на диску в config.CHROMA_PATH"


# ============================== Інструмент search_knowledge ==============================


class TestTool:
    def test_answer_is_an_envelope(self, kn, collection, monkeypatch):
        kn.index_documents(collection, [DOC_A, DOC_B, LONG], max_words=4)
        monkeypatch.setattr(kn, "get_collection", lambda: collection)

        response = json.loads(kn.search_knowledge.invoke({"query": paragraph(2)}))

        assert response["status"] == "ok"
        assert response["data"]["query"] == paragraph(2)
        assert 0 < len(response["data"]["results"]) <= config.KNOWLEDGE_TOP_K

    def test_unavailable_base_is_an_error_not_a_crash(self, kn, monkeypatch):
        """Немає ключа чи мережі — агент отримує пояснення і працює далі без бази знань."""

        def broken():
            raise ValueError("The OPENAI_API_KEY environment variable is not set.")

        monkeypatch.setattr(kn, "get_collection", broken)
        response = json.loads(kn.search_knowledge.invoke({"query": "як перевірити дублі"}))
        assert response["status"] == "error"
        assert "OPENAI_API_KEY" in response["error"]

    def test_empty_query_is_rejected(self, kn):
        response = json.loads(kn.search_knowledge.invoke({"query": "   "}))
        assert response["status"] == "error"

    def test_tool_has_a_real_description(self, kn):
        assert len(kn.search_knowledge.description) > 60

    def test_available_to_agent(self, kn):
        from agent import LLM_TOOLS

        assert kn.search_knowledge in LLM_TOOLS

    def test_system_prompt_tells_when_to_search(self):
        """Агентний RAG: модель сама вирішує, коли шукати, — але промпт має назвати, НАВІЩО."""
        from prompts import SYSTEM_PROMPTS

        assert "search_knowledge" in SYSTEM_PROMPTS[config.PROMPT_VERSION]
