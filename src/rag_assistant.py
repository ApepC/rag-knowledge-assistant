"""
rag_assistant.py — RAG knowledge base assistant
===============================================
Author: ApepC (github.com/ApepC)

Answers natural-language questions about your own documents using
retrieval-augmented generation (RAG): documents are split into chunks,
embedded locally, stored in ChromaDB, and the most relevant chunks are
passed to GPT-4o-mini to write a grounded answer.

Stack: LangChain | ChromaDB | sentence-transformers | OpenAI GPT-4o-mini | FastAPI

Usage:
    python rag_assistant.py ingest --path ./docs/
    python rag_assistant.py query  --question "What is the refund policy?"
    python rag_assistant.py serve  --port 8000
"""

import argparse
import json
import os
import sys
from pathlib import Path

try:
    import uvicorn
    from dotenv import load_dotenv
    from fastapi import FastAPI, HTTPException
    from fastapi.middleware.cors import CORSMiddleware
    from langchain_chroma import Chroma
    from langchain_community.document_loaders import DirectoryLoader, PyPDFLoader, TextLoader
    from langchain_core.output_parsers import StrOutputParser
    from langchain_core.prompts import PromptTemplate
    from langchain_text_splitters import RecursiveCharacterTextSplitter
    from pydantic import BaseModel
except ImportError as e:
    print(f"Missing dependency: {e}\nRun: pip install -r requirements.txt")
    sys.exit(1)

load_dotenv()  # reads OPENAI_API_KEY from a .env file, if there is one

# ── Configuration ────────────────────────────────────────────
CHROMA_PERSIST = "./chroma_db"
COLLECTION_NAME = "knowledge_base"
EMBEDDING_MODEL = "sentence-transformers/all-MiniLM-L6-v2"
LLM_MODEL = "gpt-4o-mini"
CHUNK_SIZE = 512
CHUNK_OVERLAP = 64
TOP_K = 4
TEMPERATURE = 0.1

RAG_PROMPT = PromptTemplate.from_template(
    """You are a helpful assistant that answers questions based strictly
on the provided context documents. If the answer is not contained in the context,
say "I don't have enough information in the provided documents to answer that."
Never fabricate or assume information not present in the context.

Context:
{context}

Question: {question}

Answer:"""
)


# ── Models ───────────────────────────────────────────────────
def get_embeddings():
    """Local sentence-transformer embeddings: no API key or cost."""
    from langchain_huggingface import HuggingFaceEmbeddings  # slow to import, so load on demand

    return HuggingFaceEmbeddings(
        model_name=EMBEDDING_MODEL,
        model_kwargs={"device": "cpu"},
        encode_kwargs={"normalize_embeddings": True},
    )


def get_llm():
    """GPT-4o-mini through the OpenAI API (reads OPENAI_API_KEY)."""
    if not os.getenv("OPENAI_API_KEY"):
        raise ValueError("OPENAI_API_KEY environment variable is not set.")
    from langchain_openai import ChatOpenAI

    return ChatOpenAI(model=LLM_MODEL, temperature=TEMPERATURE, max_tokens=1024)


def get_vector_store(embeddings=None, persist_directory: str = CHROMA_PERSIST) -> Chroma:
    """Open (or create) the persistent ChromaDB collection."""
    return Chroma(
        collection_name=COLLECTION_NAME,
        embedding_function=embeddings or get_embeddings(),
        persist_directory=persist_directory,
    )


# ── Ingestion ────────────────────────────────────────────────
def load_documents(path: str) -> list:
    """Load PDF and TXT files from a single file or a directory."""
    p = Path(path)
    if p.is_file():
        loader = PyPDFLoader(str(p)) if p.suffix.lower() == ".pdf" else TextLoader(
            str(p), encoding="utf-8"
        )
        docs = loader.load()
    elif p.is_dir():
        docs = []
        for glob, loader_cls, loader_kwargs in [
            ("**/*.pdf", PyPDFLoader, {}),
            ("**/*.txt", TextLoader, {"encoding": "utf-8"}),
        ]:
            docs.extend(
                DirectoryLoader(
                    str(p), glob=glob, loader_cls=loader_cls, loader_kwargs=loader_kwargs
                ).load()
            )
    else:
        raise FileNotFoundError(f"Path not found: {path}")
    print(f"Loaded {len(docs)} document(s) from {path}")
    return docs


def split_documents(docs: list) -> list:
    """Split documents into overlapping chunks so each fits comfortably in the prompt."""
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=CHUNK_SIZE,
        chunk_overlap=CHUNK_OVERLAP,
        separators=["\n\n", "\n", ". ", " ", ""],
    )
    return splitter.split_documents(docs)


def ingest(path: str, embeddings=None, persist_directory: str = CHROMA_PERSIST) -> int:
    """Load, chunk, embed and store documents. Returns the number of vectors stored."""
    chunks = split_documents(load_documents(path))
    if not chunks:
        print("No text found to ingest.")
        return 0
    print(f"Split into {len(chunks)} chunks; generating embeddings...")
    store = get_vector_store(embeddings, persist_directory)
    store.add_documents(chunks)
    count = store._collection.count()
    print(f"Stored {count} vectors in {persist_directory}")
    return count


# ── Question answering ───────────────────────────────────────
def format_docs(docs: list) -> str:
    return "\n\n".join(doc.page_content for doc in docs)


def answer(question: str, retriever, llm) -> dict:
    """Retrieve the most relevant chunks and ask the LLM to answer from them only."""
    docs = retriever.invoke(question)
    chain = RAG_PROMPT | llm | StrOutputParser()
    text = chain.invoke({"context": format_docs(docs), "question": question})
    return {
        "question": question,
        "answer": text,
        "sources": sorted({doc.metadata.get("source", "unknown") for doc in docs}),
        "model": LLM_MODEL,
        "retrieval_k": TOP_K,
    }


# ── FastAPI REST API ─────────────────────────────────────────
class QuestionRequest(BaseModel):
    question: str


def create_app(store=None, llm=None) -> FastAPI:
    """Build the API. Pass a store and llm to reuse them, or to test without real models."""
    store = store or get_vector_store()
    llm = llm or get_llm()
    retriever = store.as_retriever(search_kwargs={"k": TOP_K})

    app = FastAPI(
        title="RAG Knowledge Base Assistant",
        description="Natural-language Q&A over your own documents.",
        version="1.1.0",
        contact={"name": "ApepC", "url": "https://github.com/ApepC/rag-knowledge-assistant"},
    )
    app.add_middleware(
        CORSMiddleware,
        allow_origins=["*"],
        allow_methods=["*"],
        allow_headers=["*"],
    )

    @app.get("/health")
    def health():
        return {"status": "healthy", "model": LLM_MODEL, "top_k": TOP_K}

    @app.post("/ask")
    def ask_endpoint(req: QuestionRequest):
        if not req.question.strip():
            raise HTTPException(status_code=400, detail="Question cannot be empty.")
        try:
            return answer(req.question, retriever, llm)
        except Exception as e:
            raise HTTPException(status_code=500, detail=str(e)) from e

    @app.get("/stats")
    def stats():
        return {
            "collection": COLLECTION_NAME,
            "vector_count": store._collection.count(),
            "embedding_model": EMBEDDING_MODEL,
            "llm_model": LLM_MODEL,
        }

    return app


# ── CLI ──────────────────────────────────────────────────────
def main():
    parser = argparse.ArgumentParser(description="RAG Knowledge Base Assistant")
    sub = parser.add_subparsers(dest="command")

    ip = sub.add_parser("ingest", help="Ingest documents into the vector store")
    ip.add_argument("--path", required=True, help="File or directory to ingest")

    qp = sub.add_parser("query", help="Ask a single question")
    qp.add_argument("--question", required=True)

    sp = sub.add_parser("serve", help="Start the FastAPI server")
    sp.add_argument("--host", default="127.0.0.1")
    sp.add_argument("--port", type=int, default=8000)

    args = parser.parse_args()

    if args.command == "ingest":
        ingest(args.path)
    elif args.command == "query":
        retriever = get_vector_store().as_retriever(search_kwargs={"k": TOP_K})
        print(json.dumps(answer(args.question, retriever, get_llm()), indent=2))
    elif args.command == "serve":
        print(f"Starting server at http://{args.host}:{args.port} (docs at /docs)")
        uvicorn.run(create_app(), host=args.host, port=args.port)
    else:
        parser.print_help()


if __name__ == "__main__":
    main()
