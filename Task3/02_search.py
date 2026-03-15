import time
import platform
import argparse
from pathlib import Path
from langchain_community.embeddings import HuggingFaceEmbeddings
from langchain_community.vectorstores import FAISS
import torch


EMBEDDING_MODEL = "intfloat/multilingual-e5-large"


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


def load_queries(queries_file: Path) -> list[str]:
    if not queries_file.exists():
        print(f"✗ queries file not found at {queries_file.resolve()}")
        return []

    queries = [line.strip() for line in queries_file.read_text(encoding="utf-8").splitlines() if line.strip()]
    print(f"  Queries loaded: {len(queries)}")
    return queries


def load_index(index_dir: Path, embeddings: E5Embeddings) -> FAISS | None:
    if not index_dir.exists():
        print(f"✗ Index not found at {index_dir.resolve()}")
        print("  Please run build_index.py first.")
        return None

    print(f"Loading index from: {index_dir.resolve()}")
    return FAISS.load_local(index_dir, embeddings, allow_dangerous_deserialization=True)


def search(vectorstore: FAISS, queries: list[str], device: str) -> float:
    start = time.time()

    for i, query in enumerate(queries, 1):
        results = vectorstore.similarity_search_with_score(query, k=3)

        print(f"### Query {i}: {query}\n")
        print("| Rank | Score | Source | Chunk | Preview |")
        print("|------|-------|--------|-------|---------|")

        for rank, (doc, score) in enumerate(results, 1):
            preview = doc.page_content[:120].replace("\n", " ")
            source = doc.metadata.get("source", "?")
            chunk = doc.metadata.get("chunk_id", "?")
            print(f"| {rank} | {score:.4f} | {source} | {chunk} | {preview}... |")

        print()

    elapsed = time.time() - start
    return elapsed


def print_stats(queries: list[str], device: str, elapsed: float):
    print("## Search Statistics\n")
    print("| Parameter | Value |")
    print("|-----------|-------|")
    print(f"| Embedding model | `{EMBEDDING_MODEL}` |")
    print(f"| Device | {get_device_label(device)} |")
    print(f"| Queries run | {len(queries)} |")
    print(f"| Execution time | {format_elapsed(elapsed)} |")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Search FAISS index with queries from a file")
    parser.add_argument("--index", type=Path, required=True, help="Path to FAISS index directory")
    parser.add_argument("--queries", type=Path, required=True, help="Path to queries .txt file")
    return parser.parse_args()


def main():
    args = parse_args()

    print(f"Loading queries from: {args.queries.resolve()}\n")
    queries = load_queries(args.queries)
    if not queries:
        print("No queries to run. Exiting.")
        return

    print("\nDetecting device...")
    device = get_device()

    embeddings = E5Embeddings(
        model_name=EMBEDDING_MODEL,
        model_kwargs={"device": device},
        encode_kwargs={"normalize_embeddings": True},
    )

    vectorstore = load_index(args.index, embeddings)
    if not vectorstore:
        return

    print("\n## Search Results\n")
    elapsed = search(vectorstore, queries, device)

    print()
    print_stats(queries, device, elapsed)

    print("\n---\nDone!")


if __name__ == "__main__":
    main()