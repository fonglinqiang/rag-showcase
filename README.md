# rag-showcase

A RAG (Retrieval-Augmented Generation) system built with open source tools and the Claude API.

## Overview

This project demonstrates a complete RAG pipeline using:
- **Dataset**: [SQuAD](https://huggingface.co/datasets/rajpurkar/squad) (Stanford Question Answering Dataset) — Wikipedia passages from HuggingFace
- **Embeddings**: `sentence-transformers` with `all-MiniLM-L6-v2` (runs fully locally)
- **Vector Store**: ChromaDB (persistent local storage)
- **LLM**: Anthropic Claude (`claude-opus-4-8`)

## Setup

### 1. Install dependencies

```bash
pip install -r requirements.txt
```

### 2. Configure API key

```bash
cp .env.example .env
# Edit .env and set your ANTHROPIC_API_KEY
```

### 3. Ingest data

Run this once to download the SQuAD dataset, embed the documents, and store them in ChromaDB:

```bash
python scripts/ingest_data.py
```

This loads up to 5,000 unique Wikipedia passages. Ingestion takes a few minutes on first run; subsequent runs skip if the collection is already populated.

### 4. Ask questions

```bash
python main.py
```

Type any question about topics covered in Wikipedia (history, science, sports, etc.) and the system will:
1. Retrieve the top 5 most relevant passages via cosine similarity
2. Send them as context to Claude
3. Return a grounded answer with source references

## Project Structure

```
rag-showcase/
├── main.py                 # Interactive CLI
├── requirements.txt
├── .env.example
├── src/
│   ├── ingest.py           # HuggingFace dataset loader
│   ├── retriever.py        # ChromaDB vector store + embeddings
│   └── rag.py              # RAG pipeline (retrieval + Claude generation)
└── scripts/
    └── ingest_data.py      # One-time data ingestion script
```

## Example

```
Question: Who wrote the theory of general relativity?

Searching and generating answer...

Answer: Albert Einstein developed the theory of general relativity, which he published in 1915.

Sources:
  [1] Albert Einstein (distance: 0.142)
  [2] General relativity (distance: 0.198)
  ...
```
