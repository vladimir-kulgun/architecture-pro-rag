import os

from langchain_community.vectorstores import FAISS
from langchain_community.embeddings import HuggingFaceEmbeddings
from langchain_ollama import ChatOllama
from langchain_core.messages import SystemMessage, HumanMessage

from prompts import SYSTEM_PROMPT_BASE, FEW_SHOT_EXAMPLES


EMBEDDING_MODEL = "intfloat/multilingual-e5-large"
TOP_K = 5


class E5Embeddings(HuggingFaceEmbeddings):
    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        prefixed = [f"passage: {text}" for text in texts]
        return super().embed_documents(prefixed)

    def embed_query(self, text: str) -> list[float]:
        return super().embed_query(f"query: {text}")


class RagEngine:

    def __init__(self, index_dir: str):
        self.index_dir = index_dir
        self.vectorstore: FAISS = self._load_index()

    def _load_index(self) -> FAISS:
        print("Loading embedding model...")
        embeddings = E5Embeddings(
            model_name=EMBEDDING_MODEL,
            model_kwargs={"device": "cpu"},
            encode_kwargs={"normalize_embeddings": True},
        )
        print(f"Loading FAISS index from {os.path.abspath(self.index_dir)}...")
        return FAISS.load_local(
            self.index_dir, embeddings, allow_dangerous_deserialization=True
        )

    @staticmethod
    def format_context(docs) -> str:
        parts = []
        for i, doc in enumerate(docs, 1):
            source = doc.metadata.get("source", "unknown")
            chunk_id = doc.metadata.get("chunk_id", "?")
            parts.append(f"[Document {i}: {source} (chunk {chunk_id})]\n{doc.page_content.strip()}")
        return "\n\n".join(parts)

    @staticmethod
    def build_user_message(context: str, question: str) -> str:
        return f"""{FEW_SHOT_EXAMPLES}

Теперь ответь на реальный вопрос.

Контекст из базы знаний:

{context}

Вопрос: {question}"""

    def retrieve(self, question: str) -> list:
        results = self.vectorstore.similarity_search_with_score(question, k=TOP_K)
        return [doc for doc, _ in results]

    def build_messages(self, question: str, docs: list) -> list:
        context = self.format_context(docs)
        return [
            SystemMessage(content=SYSTEM_PROMPT_BASE),
            HumanMessage(content=self.build_user_message(context, question)),
        ]

    def answer(self, question: str) -> str:
        if not hasattr(self, "_llm"):
            self._llm = ChatOllama(model="llama3.1", temperature=0, num_ctx=4096)
        docs = self.retrieve(question)
        messages = self.build_messages(question, docs)
        return self._llm.invoke(messages).content