"""
Single embedding factory — the counterpart to utils/llm.py.

This function was previously copy-pasted into ingest.py, retriever.py,
verify_store.py, api.py and evaluation/build_golden_dataset.py, and the copies
had drifted: some used the deprecated langchain_community classes, others the
modern langchain_huggingface / langchain_openai ones. Changing provider meant
editing five files and hoping they agreed.

Dimensions must match the persisted Chroma collection or retrieval fails:
  local (BAAI/bge-small-en-v1.5) 384 | openai 1536 | openai-large 3072
"""

from functools import lru_cache

from config import EMBEDDING_MODEL, EMBEDDING_PROVIDER


@lru_cache(maxsize=4)
def _cached(provider: str, model: str):
    """Cached so the local model loads from disk once per process, not per call."""
    if provider == "local":
        from langchain_huggingface import HuggingFaceEmbeddings
        return HuggingFaceEmbeddings(model_name=model)

    from langchain_openai import OpenAIEmbeddings
    return OpenAIEmbeddings(model=model)


def build_embeddings(provider: str = None, model: str = None):
    """Return the embedding function for the configured provider."""
    return _cached(provider or EMBEDDING_PROVIDER, model or EMBEDDING_MODEL)


def store_dimensions(chroma_path: str) -> int | None:
    """Dimensionality of the persisted collection, or None if there isn't one."""
    import sqlite3
    from pathlib import Path

    db = Path(chroma_path) / "chroma.sqlite3"
    if not db.exists():
        return None
    try:
        con = sqlite3.connect(str(db))
        row = con.execute("SELECT dimension FROM collections LIMIT 1").fetchone()
        con.close()
        return row[0] if row else None
    except Exception:  # noqa: BLE001
        return None
