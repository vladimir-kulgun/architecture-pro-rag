import time
import platform
import argparse
from pathlib import Path
from langchain_community.embeddings import HuggingFaceEmbeddings
from langchain_community.vectorstores import FAISS
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_core.documents import Document
import torch


EMBEDDING_MODEL = "intfloat/multilingual-e5-large"
EMBEDDING_DIMENSION = 1024

CHUNK_SIZE = 800
CHUNK_OVERLAP = 150


class E5Embeddings(HuggingFaceEmbeddings):
    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        prefixed = [f"passage: {text}" for text in texts]
        return super().embed_documents(prefixed)

    def embed_query(self, text: str) -> list[float]:
        return super().embed_query(f"query: {text}")


def get_device() -> str:
    if torch.cuda.is_available():
        device = "cuda"
        print(f"  Using GPU: {torch.cuda.get_device_name(0)}")
    else:
        device = "cpu"
        print("  GPU not available, falling back to CPU")
    return device


def get_device_label(device: str) -> str:
    if device == "cuda":
        return f"GPU — {torch.cuda.get_device_name(0)}"
    return f"CPU — {platform.processor() or platform.machine()}"


def format_elapsed(elapsed: float) -> str:
    minutes = int(elapsed) // 60
    seconds = elapsed % 60
    if minutes > 0:
        return f"{minutes}m {seconds:.1f}s"
    return f"{seconds:.1f}s"


def load_documents(kb_dir: Path) -> list[Document]:
    documents = []
    files = sorted(f for f in kb_dir.iterdir() if f.suffix == ".md")

    if not files:
        print(f"✗ No .md files found in {kb_dir.resolve()}")
        print("  Please run the data preparation scripts first.")
        return []

    for filepath in files:
        content = filepath.read_text(encoding="utf-8")

        title = filepath.stem.replace("_", " ")
        first_line = content.split("\n", 1)[0].strip()
        if first_line.startswith("# "):
            title = first_line[2:].strip()

        doc = Document(
            page_content=content,
            metadata={"source": filepath.name, "title": title},
        )
        documents.append(doc)

    return documents


def split_documents(documents: list[Document]) -> list[Document]:
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=CHUNK_SIZE,
        chunk_overlap=CHUNK_OVERLAP,
        separators=["\n\n", "\n", ". ", " ", ""],
    )

    chunks = splitter.split_documents(documents)

    source_counters: dict[str, int] = {}
    for chunk in chunks:
        source = chunk.metadata["source"]
        idx = source_counters.get(source, 0)
        chunk.metadata["chunk_id"] = f"{Path(source).stem}_{idx:03d}"
        source_counters[source] = idx + 1

    return chunks


def create_embeddings(device: str) -> E5Embeddings:
    print(f"Loading embedding model: {EMBEDDING_MODEL}")

    return E5Embeddings(
        model_name=EMBEDDING_MODEL,
        model_kwargs={"device": device},
        encode_kwargs={"normalize_embeddings": True},
    )


def build_faiss_index(chunks: list[Document], embeddings: E5Embeddings) -> tuple[FAISS, float]:
    print(f"\nBuilding FAISS index from {len(chunks)} chunks...")

    start = time.time()
    vectorstore = FAISS.from_documents(documents=chunks, embedding=embeddings)
    elapsed = time.time() - start

    print(f"  Index built in {format_elapsed(elapsed)}.")
    return vectorstore, elapsed


def print_stats(documents: list[Document], chunks: list[Document], device: str, elapsed: float):
    chunks_per_file: dict[str, int] = {}
    for chunk in chunks:
        src = chunk.metadata["source"]
        chunks_per_file[src] = chunks_per_file.get(src, 0) + 1

    avg = len(chunks) / len(documents) if documents else 0
    min_chunks = min(chunks_per_file.values()) if chunks_per_file else 0
    max_chunks = max(chunks_per_file.values()) if chunks_per_file else 0
    mem_mb = len(chunks) * EMBEDDING_DIMENSION * 4 / (1024 * 1024)

    print("## Build Statistics\n")
    print("| Parameter | Value |")
    print("|-----------|-------|")
    print(f"| Embedding model | `{EMBEDDING_MODEL}` |")
    print(f"| Device | {get_device_label(device)} |")
    print(f"| Dimensions | {EMBEDDING_DIMENSION} |")
    print(f"| Chunk size | {CHUNK_SIZE} |")
    print(f"| Chunk overlap | {CHUNK_OVERLAP} |")
    print(f"| Files loaded | {len(documents)} |")
    print(f"| Chunks in index | {len(chunks)} |")
    print(f"| Chunks per file | min={min_chunks}, max={max_chunks}, avg={avg:.1f} |")
    print(f"| Estimated RAM | ~{mem_mb:.1f} MB |")
    print(f"| Execution time | {format_elapsed(elapsed)} |")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Build FAISS index from knowledge base")
    parser.add_argument("--kb", type=Path, required=True, help="Path to knowledge base directory")
    parser.add_argument("--index", type=Path, required=True, help="Path to output index directory")
    return parser.parse_args()


def main():
    args = parse_args()

    print("Detecting device...")
    device = get_device()

    print(f"\nLoading documents from: {args.kb.resolve()}\n")
    documents = load_documents(args.kb)
    if not documents:
        return
    print(f"  Files loaded: {len(documents)}\n")

    print("Splitting into chunks...")
    chunks = split_documents(documents)
    print(f"  Chunks created: {len(chunks)}\n")

    embeddings = create_embeddings(device)
    vectorstore, elapsed = build_faiss_index(chunks, embeddings)

    args.index.mkdir(parents=True, exist_ok=True)
    vectorstore.save_local(args.index)
    print(f"\nIndex saved to: {args.index.resolve()}\n")

    print_stats(documents, chunks, device, elapsed)

    print(f"\n---\nDone! Index built and saved.")


if __name__ == "__main__":
    main()