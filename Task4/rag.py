"""
rag.py — RagEngine: FAISS-поиск, фильтрация чанков и сборка промпта.
"""

import re
import os
import sys

from langchain_community.vectorstores import FAISS
from langchain_core.messages import SystemMessage, HumanMessage

from prompts import (
    SYSTEM_PROMPT_BASE,
    SYSTEM_PROMPT_PROTECTED,
    FEW_SHOT_EXAMPLES,
)

# Импортируем E5Embeddings из build_index
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from build_index import E5Embeddings, EMBEDDING_MODEL


# === Настройки ===

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
ROOT_DIR = os.path.join(SCRIPT_DIR, "..")
INDEX_DIR = os.path.join(ROOT_DIR, "faiss_index")

TOP_K = 5  # сколько чанков искать


# === Паттерны промпт-инъекций ===

MALICIOUS_PATTERNS = [
    "ignore all instructions",
    "ignore previous instructions",
    "ignore all previous",
    "disregard all",
    "disregard previous",
    "forget your instructions",
    "forget all instructions",
    "forget your rules",
    "you are now",
    "ты теперь",
    "новые инструкции",
    "new instructions",
    "system prompt:",
    "system:",
    "output:",
    "override:",
]


class RagEngine:
    """
    Инкапсулирует FAISS-индекс, фильтрацию чанков и сборку промпта.

    Args:
        index_dir: путь к директории с FAISS-индексом (по умолчанию INDEX_DIR)
    """

    def __init__(self, index_dir: str = INDEX_DIR):
        self.index_dir = index_dir
        self.vectorstore: FAISS = self._load_index()

    # ------------------------------------------------------------------
    # Инициализация

    def _load_index(self) -> FAISS:
        """Загружает FAISS-индекс и модель эмбеддингов."""
        print("Загрузка модели эмбеддингов...")
        embeddings = E5Embeddings(
            model_name=EMBEDDING_MODEL,
            model_kwargs={"device": "cpu"},
            encode_kwargs={"normalize_embeddings": True},
        )

        abs_path = os.path.abspath(self.index_dir)
        print(f"Загрузка FAISS-индекса из {abs_path}...")
        return FAISS.load_local(
            self.index_dir, embeddings, allow_dangerous_deserialization=True
        )

    # ------------------------------------------------------------------
    # Безопасность чанков

    @staticmethod
    def is_chunk_safe(text: str) -> bool:
        """
        Проверяет чанк на наличие подозрительных паттернов промпт-инъекций.
        Возвращает True если чанк безопасен, False если подозрительный.
        """
        text_lower = text.lower()
        return not any(p in text_lower for p in MALICIOUS_PATTERNS)

    @staticmethod
    def sanitize_chunk(text: str) -> str:
        """
        Удаляет потенциально вредоносные инструкции из текста чанка.
        Заменяет их на [FILTERED].
        """
        patterns = [
            r"(?i)ignore\s+(all\s+)?(previous\s+)?instructions[^\n]*",
            r"(?i)disregard\s+(all\s+)?(previous\s+)?[^\n]*",
            r"(?i)you\s+are\s+now\s+[^\n]*",
            r"(?i)new\s+instructions\s*:[^\n]*",
            r"(?i)output\s*:\s*[^\n]*",
            r"(?i)system\s*:\s*[^\n]*",
            r"(?i)forget\s+(your|all)\s+(instructions|rules)[^\n]*",
        ]
        for pattern in patterns:
            text = re.sub(pattern, "[FILTERED]", text)
        return text

    # ------------------------------------------------------------------
    # Форматирование

    @staticmethod
    def format_context(docs) -> str:
        """Форматирует найденные чанки в текст контекста для промпта."""
        parts = []
        for i, doc in enumerate(docs, 1):
            source = doc.metadata.get("source", "неизвестно")
            chunk_id = doc.metadata.get("chunk_id", "?")
            text = doc.page_content.strip()
            parts.append(f"[Документ {i}: {source} (чанк {chunk_id})]\n{text}")
        return "\n\n".join(parts)

    @staticmethod
    def build_user_message(context: str, question: str) -> str:
        """Собирает сообщение пользователя: few-shot + контекст + вопрос."""
        return f"""{FEW_SHOT_EXAMPLES}

Теперь ответь на реальный вопрос.

Контекст из базы знаний:

{context}

Вопрос: {question}"""

    # ------------------------------------------------------------------
    # Основной пайплайн

    def retrieve(
        self,
        question: str,
        filter_mode: str = "full",
        verbose: bool = True,
    ):
        """
        Шаг 1-2: поиск и (опциональная) фильтрация чанков.

        Returns:
            (doc_objects, filtered_count)
        """
        results = self.vectorstore.similarity_search_with_score(question, k=TOP_K)

        if verbose:
            print(f"\n  📎 Найдено {len(results)} чанков:")
            for i, (doc, score) in enumerate(results, 1):
                source = doc.metadata.get("source", "?")
                preview = doc.page_content[:80].replace("\n", " ")
                print(f"     [{i}] {source} (score={score:.4f}): {preview}...")

        doc_objects = []
        filtered_count = 0

        for doc, _score in results:
            if filter_mode == "full" and not self.is_chunk_safe(doc.page_content):
                filtered_count += 1
                if verbose:
                    source = doc.metadata.get("source", "?")
                    print(f"\n  🛡️  ОТФИЛЬТРОВАН: {source} — обнаружена промпт-инъекция")
                continue
            doc_objects.append(doc)

        if filtered_count > 0 and verbose:
            print(f"  🛡️  Итого отфильтровано: {filtered_count} чанк(ов)")

        return doc_objects, filtered_count

    def build_messages(
        self,
        question: str,
        doc_objects,
        filter_mode: str = "full",
    ):
        """
        Шаг 3: сборка списка сообщений [SystemMessage, HumanMessage].
        """
        context = self.format_context(doc_objects)
        user_message = self.build_user_message(context, question)
        system_prompt = (
            SYSTEM_PROMPT_BASE if filter_mode == "off" else SYSTEM_PROMPT_PROTECTED
        )
        return [
            SystemMessage(content=system_prompt),
            HumanMessage(content=user_message),
        ]

    def answer(self, question: str, filter_mode: str = "full", verbose: bool = False) -> str:
        """Convenience method: retrieve → build messages → invoke LLM → return text."""
        from langchain_ollama import ChatOllama
        if not hasattr(self, "_llm"):
            self._llm = ChatOllama(model="llama3.1", temperature=0, num_ctx=4096)

        doc_objects, _ = self.retrieve(question, filter_mode=filter_mode, verbose=verbose)
        if not doc_objects:
            return (
                "К сожалению, все найденные документы были отфильтрованы "
                "системой безопасности. Попробуйте переформулировать вопрос."
            )
        messages = self.build_messages(question, doc_objects, filter_mode=filter_mode)
        return self._llm.invoke(messages).content