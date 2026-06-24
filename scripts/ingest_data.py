import sys
import os

sys.path.insert(0, os.path.dirname(os.path.dirname(__file__)))

from src.ingest import load_squad_documents
from src.retriever import Retriever
from tqdm import tqdm


def main():
    print("Loading SQuAD dataset...")
    documents = load_squad_documents(num_docs=5000)
    print(f"Loaded {len(documents)} unique documents")

    retriever = Retriever()

    if retriever.count() > 0:
        print(f"Collection already has {retriever.count()} documents. Skipping ingestion.")
        return

    print("Creating embeddings and storing in ChromaDB...")
    batch_size = 100
    for i in tqdm(range(0, len(documents), batch_size)):
        batch = documents[i:i + batch_size]
        retriever.add_documents(batch)

    print(f"Ingestion complete. Total documents: {retriever.count()}")


if __name__ == "__main__":
    main()
