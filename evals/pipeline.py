"""Repo-specific eval steps for the Rag service.

Everything that touches the real system lives here: database schema, seeding
the fixture knowledge base, retrieval and answer generation. The runner
(``evals/run_evals.py``) stays generic and testable.
"""
from __future__ import annotations

import json
import logging
import os
from pathlib import Path

logger = logging.getLogger(__name__)

ROOT = Path(__file__).resolve().parent.parent
KB_PATH = Path(__file__).resolve().parent / "fixtures" / "kb.json"
EMBEDDING_DIM = 384

_app = None


def get_app():
    """Import the FastAPI module once, after .env is loaded.

    ``main`` opens the connection pool at import time, so it must only be
    imported when the database environment variables are configured.
    """
    global _app
    if _app is None:
        from dotenv import load_dotenv

        load_dotenv(ROOT / ".env")
        import main  # noqa: PLC0415 - deliberately lazy

        _app = main
    return _app


def load_kb() -> list[dict]:
    return json.loads(KB_PATH.read_text(encoding="utf-8"))


def _raw_connection():
    """Plain psycopg2 connection, without pgvector type registration.

    The app's pool calls register_vector() on every checkout, which fails
    until CREATE EXTENSION vector has run at least once, so schema bootstrap
    must not go through it.
    """
    import psycopg2  # noqa: PLC0415 - keep module import light for offline tests

    return psycopg2.connect(
        dbname=os.getenv("DB_NAME"),
        user=os.getenv("DB_USER"),
        password=os.getenv("DB_PASSWORD"),
        host=os.getenv("DB_HOST"),
        port=os.getenv("DB_PORT"),
    )


def init_schema() -> None:
    """Create the pgvector extension, table and index if they are missing."""
    from dotenv import load_dotenv

    load_dotenv(ROOT / ".env")
    conn = _raw_connection()
    try:
        cur = conn.cursor()
        cur.execute("CREATE EXTENSION IF NOT EXISTS vector")
        cur.execute(
            f"""
            CREATE TABLE IF NOT EXISTS document_sections (
                id BIGSERIAL PRIMARY KEY,
                content TEXT NOT NULL,
                meta JSONB,
                embedding VECTOR({EMBEDDING_DIM})
            )
            """
        )
        cur.execute(
            """
            CREATE INDEX IF NOT EXISTS document_sections_hnsw_idx
            ON document_sections USING hnsw (embedding vector_cosine_ops)
            """
        )
        conn.commit()
        cur.close()
    finally:
        conn.close()


def seed_kb(force: bool = False) -> int:
    """Insert the fixture KB chunks that are not in the database yet."""
    app = get_app()
    conn = app.get_connection()
    inserted = 0
    try:
        cur = conn.cursor()
        for document in load_kb():
            source = document["source"]
            if force:
                cur.execute(
                    "DELETE FROM document_sections WHERE meta->>'source' = %s", (source,)
                )
            for index, content in enumerate(document["chunks"]):
                cur.execute(
                    """
                    SELECT 1 FROM document_sections
                    WHERE meta->>'source' = %s AND (meta->>'chunk_index')::int = %s
                    LIMIT 1
                    """,
                    (source, index),
                )
                if cur.fetchone():
                    continue
                embedding = app.embedder.encode(content).tolist()
                cur.execute(
                    "INSERT INTO document_sections (content, meta, embedding) VALUES (%s, %s, %s)",
                    (content, json.dumps({"source": source, "chunk_index": index}), embedding),
                )
                inserted += 1
        conn.commit()
        cur.close()
    finally:
        app.release_connection(conn)
    return inserted


def content_source_map() -> dict[str, str]:
    mapping: dict[str, str] = {}
    for document in load_kb():
        for chunk in document["chunks"]:
            mapping[chunk.strip()] = document["source"]
    return mapping


def _source_for(content: str, mapping: dict[str, str]) -> str:
    key = content.strip()
    if key in mapping:
        return mapping[key]
    for known, source in mapping.items():
        if key[:120] == known[:120]:
            return source
    return "unknown"


def _normalize(question: str, chunks: list) -> dict:
    mapping = content_source_map()
    contexts = [content for content, _score in chunks]
    return {
        "question": question,
        "contexts": contexts,
        "sources": [_source_for(content, mapping) for content in contexts],
    }


def retrieve(question: str, top_k: int = 5) -> dict:
    """Retrieve chunks for one question without calling the LLM."""
    return _normalize(question, get_app().retrieve_chunks(question, top_k=top_k))


def run_question(question: str, top_k: int = 5) -> dict:
    """Retrieve and answer one question with the real pipeline."""
    app = get_app()
    chunks = app.retrieve_chunks(question, top_k=top_k)
    answer = app.generate_answer(question, chunks)
    result = _normalize(question, chunks)
    result["answer"] = answer
    return result
