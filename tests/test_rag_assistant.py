"""Tests for rag_assistant.py.

Fake embeddings and a fake chat model stand in for sentence-transformers and OpenAI, so the
tests need no API key, model download or network. ChromaDB runs for real in a temp folder.
"""

import os

import pytest
from fastapi.testclient import TestClient
from langchain_core.documents import Document
from langchain_core.embeddings import DeterministicFakeEmbedding
from langchain_core.language_models import FakeListChatModel

import rag_assistant as rag

SAMPLE = os.path.join(os.path.dirname(__file__), "..", "docs", "sample.txt")


@pytest.fixture
def store(tmp_path):
    embeddings = DeterministicFakeEmbedding(size=64)
    rag.ingest(SAMPLE, embeddings=embeddings, persist_directory=str(tmp_path))
    return rag.get_vector_store(embeddings, persist_directory=str(tmp_path))


def test_split_documents_keeps_chunks_within_the_size_limit():
    long_text = "Refunds are processed within 5-7 business days. " * 60

    chunks = rag.split_documents([Document(page_content=long_text)])

    assert len(chunks) > 1
    assert all(len(chunk.page_content) <= rag.CHUNK_SIZE for chunk in chunks)


def test_load_documents_reads_txt_files_from_a_folder(tmp_path):
    (tmp_path / "a.txt").write_text("Support hours are 9 to 5.", encoding="utf-8")
    (tmp_path / "notes.md").write_text("ignored", encoding="utf-8")

    docs = rag.load_documents(str(tmp_path))

    assert [doc.page_content for doc in docs] == ["Support hours are 9 to 5."]
    assert docs[0].metadata["source"].endswith("a.txt")


def test_load_documents_rejects_a_missing_path(tmp_path):
    with pytest.raises(FileNotFoundError):
        rag.load_documents(str(tmp_path / "missing"))


def test_ingest_stores_the_sample_document(store):
    assert store._collection.count() > 0


def test_answer_uses_the_llm_reply_and_lists_sources(store):
    llm = FakeListChatModel(responses=["Customers may request a full refund within 30 days."])
    retriever = store.as_retriever(search_kwargs={"k": 2})

    result = rag.answer("What is the refund policy?", retriever, llm)

    assert result["answer"] == "Customers may request a full refund within 30 days."
    assert result["sources"] and result["sources"][0].endswith("sample.txt")
    assert result["model"] == rag.LLM_MODEL


def test_api_endpoints(store):
    llm = FakeListChatModel(responses=["Monday through Friday, 9am to 5pm EST."])
    client = TestClient(rag.create_app(store=store, llm=llm))

    assert client.get("/health").json()["status"] == "healthy"
    assert client.get("/stats").json()["vector_count"] == store._collection.count()
    assert client.post("/ask", json={"question": "  "}).status_code == 400

    response = client.post("/ask", json={"question": "When is support open?"})

    assert response.status_code == 200
    assert response.json()["answer"] == "Monday through Friday, 9am to 5pm EST."


def test_llm_requires_an_api_key(monkeypatch):
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    with pytest.raises(ValueError, match="OPENAI_API_KEY"):
        rag.get_llm()
