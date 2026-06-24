import chromadb
from sentence_transformers import SentenceTransformer
from typing import List, Dict
import hashlib


class Retriever:
    def __init__(self, collection_name: str = "rag_docs"):
        self.client = chromadb.PersistentClient(path="./chroma_db")
        self.model = SentenceTransformer("all-MiniLM-L6-v2")
        self.collection = self.client.get_or_create_collection(
            name=collection_name,
            metadata={"hnsw:space": "cosine"}
        )

    def add_documents(self, documents: List[Dict], batch_size: int = 100):
        for i in range(0, len(documents), batch_size):
            batch = documents[i:i + batch_size]
            texts = [doc["text"] for doc in batch]
            metadatas = [doc["metadata"] for doc in batch]
            ids = [hashlib.md5(doc["text"].encode()).hexdigest() for doc in batch]
            embeddings = self.model.encode(texts).tolist()
            self.collection.upsert(
                documents=texts,
                embeddings=embeddings,
                metadatas=metadatas,
                ids=ids
            )

    def retrieve(self, query: str, top_k: int = 5) -> List[Dict]:
        query_embedding = self.model.encode(query).tolist()
        results = self.collection.query(
            query_embeddings=[query_embedding],
            n_results=top_k
        )
        documents = []
        for i, doc in enumerate(results["documents"][0]):
            documents.append({
                "text": doc,
                "metadata": results["metadatas"][0][i],
                "distance": results["distances"][0][i]
            })
        return documents

    def count(self) -> int:
        return self.collection.count()
