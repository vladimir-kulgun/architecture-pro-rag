import argparse
from time import sleep
from dotenv import load_dotenv
load_dotenv()
from rag import RagEngine

def handle_message(query: str, rag: RagEngine):
    print("Thinking...")
    answer = rag.answer(query)
    print(answer)

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--index", required=True, help="Path to FAISS index directory")
    args = parser.parse_args()

    rag = RagEngine(index_dir=args.index)
    print("CLI RAG bot started")
    while True:
        query = input("Input query: ")
        handle_message(query, rag)
        sleep(1)

if __name__ == "__main__":
    main()