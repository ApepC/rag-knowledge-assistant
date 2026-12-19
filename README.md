# RAG Knowledge Base Assistant

[![CI](https://github.com/ApepC/rag-knowledge-assistant/actions/workflows/ci.yml/badge.svg)](https://github.com/ApepC/rag-knowledge-assistant/actions/workflows/ci.yml)
![Python](https://img.shields.io/badge/Python-3.11+-3776AB?logo=python&logoColor=white)
![LangChain](https://img.shields.io/badge/LangChain-1C3C3C)
![ChromaDB](https://img.shields.io/badge/ChromaDB-vector_store-orange)
![OpenAI](https://img.shields.io/badge/OpenAI-GPT--4o--mini-412991?logo=openai)
![FastAPI](https://img.shields.io/badge/FastAPI-REST_API-009688?logo=fastapi&logoColor=white)

Ask questions about your own documents in plain English. This is a retrieval-augmented
generation (RAG) pipeline: it finds the passages most relevant to a question and has
GPT-4o-mini answer from those passages only.

A portfolio project by [ApepC](https://github.com/ApepC), built while working through
DataCamp's AI Engineer track.

---

## How it works

```
Documents (PDF / TXT)
        │
        ▼
 ┌─────────────────┐
 │  Text chunking  │  RecursiveCharacterTextSplitter
 │  512 / 64       │  chunk size / overlap
 └────────┬────────┘
          ▼
 ┌─────────────────┐
 │   Embeddings    │  sentence-transformers/all-MiniLM-L6-v2
 │  (local, free)  │  runs on CPU, no API cost
 └────────┬────────┘
          ▼
 ┌─────────────────┐
 │    ChromaDB     │  persistent local vector store
 └────────┬────────┘
          │  top 4 most similar chunks
          ▼
 ┌─────────────────┐
 │  GPT-4o-mini    │  prompt | LLM chain that answers only
 │  + RAG prompt   │  from the retrieved context
 └────────┬────────┘
          ▼
 ┌─────────────────┐
 │  FastAPI REST   │  POST /ask   GET /stats   GET /health
 └─────────────────┘
```

---

## Quick start

```bash
# 1. Clone
git clone https://github.com/ApepC/rag-knowledge-assistant.git
cd rag-knowledge-assistant

# 2. Install dependencies
pip install -r requirements.txt

# 3. Put your OpenAI API key in .env
cp .env.example .env

# 4. Ingest documents (the first run downloads the small embedding model)
python src/rag_assistant.py ingest --path ./docs/

# 5. Ask a question
python src/rag_assistant.py query --question "What is the refund policy?"

# 6. Start the REST API on http://127.0.0.1:8000 (interactive docs at /docs)
python src/rag_assistant.py serve
```

---

## API

| Method | Endpoint | Description |
|--------|----------|-------------|
| `POST` | `/ask` | Ask a question; returns an answer and its source files |
| `GET` | `/health` | Health check |
| `GET` | `/stats` | Vector count and model names |

```bash
curl -X POST http://127.0.0.1:8000/ask \
  -H "Content-Type: application/json" \
  -d '{"question": "What is the refund policy?"}'
```

The response has this shape:

```json
{
  "question": "What is the refund policy?",
  "answer": "Customers may request a full refund within 30 days of purchase...",
  "sources": ["docs/sample.txt"],
  "model": "gpt-4o-mini",
  "retrieval_k": 4
}
```

---

## Concepts it demonstrates

- **Retrieval-augmented generation:** grounds the model's answer in your documents.
- **Recursive chunking with overlap:** splits text on paragraph, line and sentence breaks
  so chunks keep their context.
- **Local embeddings:** `sentence-transformers` creates embeddings on your machine for free.
- **Vector search:** ChromaDB returns the chunks most similar to the question.
- **Prompt design:** the prompt tells the model to say when the documents don't contain
  the answer instead of guessing.
- **LangChain composition:** the answer step is a `prompt | llm | parser` chain.
- **REST API:** FastAPI with Pydantic request validation.

---

## Tests

CI runs a lint check and tests on every push. The tests use fake embeddings and a fake chat
model, so they need no API key or model download; ChromaDB runs for real in a temp folder.

```bash
pip install -r requirements-dev.txt
pytest
```

---

## Project structure

```
rag-knowledge-assistant/
├── src/
│   └── rag_assistant.py   # ingest, query, serve
├── tests/
│   ├── conftest.py
│   └── test_rag_assistant.py
├── docs/
│   └── sample.txt         # sample knowledge base document
├── .github/workflows/
│   └── ci.yml             # lint + tests
├── requirements.txt
├── requirements-dev.txt
├── pytest.ini
├── .env.example
└── LICENSE
```

---

## License

[MIT](LICENSE)
