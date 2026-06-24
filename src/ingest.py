from datasets import load_dataset
from typing import List, Dict


def load_squad_documents(num_docs: int = 5000) -> List[Dict]:
    dataset = load_dataset("squad", split="train")
    seen = set()
    documents = []
    for item in dataset:
        context = item["context"]
        title = item["title"]
        if context not in seen:
            seen.add(context)
            documents.append({
                "text": context,
                "metadata": {"title": title, "source": "squad"}
            })
        if len(documents) >= num_docs:
            break
    return documents
