import anthropic
import os
from .retriever import Retriever
from typing import List, Dict


class RAGPipeline:
    def __init__(self):
        self.retriever = Retriever()
        self.client = anthropic.Anthropic(api_key=os.environ.get("ANTHROPIC_API_KEY"))

    def query(self, question: str, top_k: int = 5) -> Dict:
        docs = self.retriever.retrieve(question, top_k=top_k)
        context = "\n\n".join([
            f"[{i+1}] {doc['text']}"
            for i, doc in enumerate(docs)
        ])
        system_prompt = (
            "You are a helpful assistant that answers questions based on the provided context. "
            "Use only the information from the context to answer. "
            "If the context doesn't contain enough information, say so."
        )
        user_prompt = (
            f"Context:\n{context}\n\n"
            f"Question: {question}\n\n"
            "Please answer the question based on the context above."
        )
        response = self.client.messages.create(
            model="claude-opus-4-8",
            max_tokens=1024,
            system=system_prompt,
            messages=[{"role": "user", "content": user_prompt}]
        )
        return {
            "answer": response.content[0].text,
            "sources": docs,
            "question": question
        }
