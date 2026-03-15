"""
update_index.py — автоматическое обновление FAISS-индекса из локальной папки docs/

Запуск:
    python update_index.py --docs docs/ --index index/

Поддерживаемые форматы: .md, .txt, .pdf
"""

import argparse
import hashlib
import json
import logging
import os
import sys
import time
from datetime import datetime
from pathlib import Path

# ── сторонние зависимости ────────────────────────────────────────────────────
try:
    from langchain_community.vectorstores import FAISS
    from langchain_community.embeddings import HuggingFaceEmbeddings
    from langchain.text_splitter import RecursiveCharacterTextSplitter
    from langchain_core.documents import Document
except ImportError as e:
    print(f"[ERROR] Missing dependency: {e}")
    print("Run: pip install langchain langchain-community faiss-cpu sentence-transformers")
    sys.exit(1)

# ── константы ────────────────────────────────────────────────────────────────
EMBEDDING_MODEL   = "intfloat/multilingual-e5-large"
CHUNK_SIZE        = 512
CHUNK_OVERLAP     = 64
STATE_FILE        = "docs_state.json"   # хранит md5 → mtime каждого файла
LOG_FILE          = "update_index.log"
SUPPORTED_EXTS    = {".md", ".txt", ".pdf"}


# ── логирование ──────────────────────────────────────────────────────────────
def setup_logging(log_file: str) -> logging.Logger:
    logger = logging.getLogger("update_index")
    logger.setLevel(logging.INFO)
    fmt = logging.Formatter("%(asctime)s  %(levelname)-8s  %(message)s",
                            datefmt="%Y-%m-%d %H:%M:%S")

    fh = logging.FileHandler(log_file, encoding="utf-8")
    fh.setFormatter(fmt)

    sh = logging.StreamHandler(sys.stdout)
    sh.setFormatter(fmt)

    logger.addHandler(fh)
    logger.addHandler(sh)
    return logger


# ── хэш файла ────────────────────────────────────────────────────────────────
def file_md5(path: Path) -> str:
    h = hashlib.md5()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


# ── состояние (какие файлы уже проиндексированы) ─────────────────────────────
def load_state(state_path: str) -> dict:
    if os.path.exists(state_path):
        with open(state_path, encoding="utf-8") as f:
            return json.load(f)
    return {}


def save_state(state: dict, state_path: str) -> None:
    with open(state_path, "w", encoding="utf-8") as f:
        json.dump(state, f, indent=2, ensure_ascii=False)


# ── чтение документов ────────────────────────────────────────────────────────
def read_file(path: Path) -> str:
    if path.suffix == ".pdf":
        try:
            from pypdf import PdfReader
            reader = PdfReader(str(path))
            return "\n".join(page.extract_text() or "" for page in reader.pages)
        except ImportError:
            raise ImportError("pypdf not installed. Run: pip install pypdf")
    else:
        return path.read_text(encoding="utf-8", errors="replace")


# ── поиск новых / изменённых файлов ──────────────────────────────────────────
def find_changed_files(docs_dir: Path, state: dict) -> tuple[list[Path], list[str]]:
    """
    Возвращает:
        new_or_changed  — список Path файлов для переиндексации
        deleted_keys    — список ключей (str(path)) удалённых файлов
    """
    current_keys = set()
    new_or_changed: list[Path] = []

    for path in sorted(docs_dir.rglob("*")):
        if path.suffix.lower() not in SUPPORTED_EXTS:
            continue
        key = str(path)
        current_keys.add(key)
        md5 = file_md5(path)
        if state.get(key, {}).get("md5") != md5:
            new_or_changed.append(path)

    deleted_keys = [k for k in state if k not in current_keys]
    return new_or_changed, deleted_keys


# ── эмбеддинги ───────────────────────────────────────────────────────────────
class E5Embeddings(HuggingFaceEmbeddings):
    def embed_documents(self, texts):
        return super().embed_documents([f"passage: {t}" for t in texts])

    def embed_query(self, text):
        return super().embed_query(f"query: {text}")


def get_embeddings() -> E5Embeddings:
    return E5Embeddings(
        model_name=EMBEDDING_MODEL,
        model_kwargs={"device": "cpu"},
        encode_kwargs={"normalize_embeddings": True},
    )


# ── чанкование ───────────────────────────────────────────────────────────────
def chunk_document(path: Path, text: str) -> list[Document]:
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=CHUNK_SIZE,
        chunk_overlap=CHUNK_OVERLAP,
        separators=["\n\n", "\n", ". ", " ", ""],
    )
    chunks = splitter.split_text(text)
    return [
        Document(
            page_content=chunk,
            metadata={"source": path.name, "path": str(path), "chunk_id": i},
        )
        for i, chunk in enumerate(chunks)
    ]


# ── основная логика ───────────────────────────────────────────────────────────
def update_index(docs_dir: Path, index_dir: Path, logger: logging.Logger) -> dict:
    start_time = time.time()
    stats = {
        "started_at": datetime.now().isoformat(timespec="seconds"),
        "files_added": 0,
        "files_deleted": 0,
        "chunks_added": 0,
        "errors": [],
    }

    state_path = index_dir / STATE_FILE
    state = load_state(str(state_path))

    logger.info("Scanning docs dir: %s", docs_dir.resolve())
    changed_files, deleted_keys = find_changed_files(docs_dir, state)

    if not changed_files and not deleted_keys:
        logger.info("No changes detected. Index is up to date.")
        stats["finished_at"] = datetime.now().isoformat(timespec="seconds")
        stats["elapsed_sec"] = round(time.time() - start_time, 1)
        return stats

    logger.info("Changed/new files: %d  |  Deleted: %d",
                len(changed_files), len(deleted_keys))

    # Загружаем эмбеддинги один раз
    logger.info("Loading embedding model: %s", EMBEDDING_MODEL)
    embeddings = get_embeddings()

    # Загружаем или создаём индекс
    index_faiss = index_dir / "index.faiss"
    if index_faiss.exists():
        logger.info("Loading existing FAISS index from %s", index_dir)
        vectorstore = FAISS.load_local(
            str(index_dir), embeddings, allow_dangerous_deserialization=True
        )
    else:
        logger.info("No existing index — will create a new one.")
        vectorstore = None

    # Обрабатываем новые / изменённые файлы
    all_new_docs: list[Document] = []
    for path in changed_files:
        try:
            text = read_file(path)
            chunks = chunk_document(path, text)
            all_new_docs.extend(chunks)
            md5 = file_md5(path)
            state[str(path)] = {"md5": md5, "indexed_at": datetime.now().isoformat()}
            stats["files_added"] += 1
            stats["chunks_added"] += len(chunks)
            logger.info("  ✓ %s  →  %d chunks", path.name, len(chunks))
        except Exception as exc:
            msg = f"{path.name}: {exc}"
            stats["errors"].append(msg)
            logger.error("  ✗ %s", msg)

    # Добавляем чанки в индекс
    if all_new_docs:
        if vectorstore is None:
            vectorstore = FAISS.from_documents(all_new_docs, embeddings)
        else:
            vectorstore.add_documents(all_new_docs)

    # Удаляем устаревшие записи из state (сами чанки из FAISS удалить сложнее
    # без перестройки — логируем, из state убираем)
    for key in deleted_keys:
        del state[key]
        stats["files_deleted"] += 1
        logger.info("  ✗ removed from state: %s", key)

    # Сохраняем индекс и state
    if vectorstore is not None:
        index_dir.mkdir(parents=True, exist_ok=True)
        vectorstore.save_local(str(index_dir))
        total_vectors = vectorstore.index.ntotal
        logger.info("Index saved. Total vectors: %d", total_vectors)
        stats["total_vectors"] = total_vectors

    save_state(state, str(state_path))

    stats["finished_at"] = datetime.now().isoformat(timespec="seconds")
    stats["elapsed_sec"] = round(time.time() - start_time, 1)
    return stats


# ── точка входа ───────────────────────────────────────────────────────────────
def main():
    parser = argparse.ArgumentParser(description="Update FAISS knowledge-base index")
    parser.add_argument("--docs",  default="docs/",  help="Folder with source documents")
    parser.add_argument("--index", default="index/", help="FAISS index directory")
    parser.add_argument("--log",   default=LOG_FILE,  help="Log file path")
    args = parser.parse_args()

    logger = setup_logging(args.log)
    logger.info("=" * 60)
    logger.info("update_index.py started")

    docs_dir  = Path(args.docs)
    index_dir = Path(args.index)

    if not docs_dir.exists():
        logger.error("Docs directory not found: %s", docs_dir)
        sys.exit(1)

    stats = update_index(docs_dir, index_dir, logger)

    # Итоговая строка лога (требуемый формат из задания)
    ts     = stats["started_at"][:10]
    added  = stats["files_added"]
    errors = len(stats["errors"])
    logger.info("index updated at %s, %d files added, %d errors", ts, added, errors)
    logger.info("Finished in %.1f sec", stats["elapsed_sec"])
    logger.info("=" * 60)

    # JSON-дамп статистики рядом с индексом
    stats_path = index_dir / "last_run.json"
    index_dir.mkdir(parents=True, exist_ok=True)
    with open(stats_path, "w", encoding="utf-8") as f:
        json.dump(stats, f, indent=2, ensure_ascii=False)

    sys.exit(1 if stats["errors"] else 0)


if __name__ == "__main__":
    main()
