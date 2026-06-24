import os
import sys
from dotenv import load_dotenv

load_dotenv()

if not os.environ.get("ANTHROPIC_API_KEY"):
    print("Error: ANTHROPIC_API_KEY not set. Please copy .env.example to .env and set your key.")
    sys.exit(1)

from src.rag import RAGPipeline


def main():
    rag = RAGPipeline()
    print("RAG Showcase - Ask questions about the SQuAD/Wikipedia dataset")
    print("Type 'quit' to exit\n")

    while True:
        question = input("Question: ").strip()
        if question.lower() in ("quit", "exit", "q"):
            break
        if not question:
            continue

        print("\nSearching and generating answer...\n")
        result = rag.query(question)

        print(f"Answer: {result['answer']}\n")
        print("Sources:")
        for i, source in enumerate(result["sources"], 1):
            title = source["metadata"].get("title", "Unknown")
            print(f"  [{i}] {title} (distance: {source['distance']:.3f})")
        print()


if __name__ == "__main__":
    main()
