"""Ingestion: chunking strategies, metadata enrichment, blank-page guard."""

import pytest

from ingest import _drop_empty_pages
from utils.chunking import chunk_documents

# ---------------------------------------------------------------------------
# blank-page guard
# ---------------------------------------------------------------------------

def test_blank_pages_are_dropped(blank_docs):
    """
    Scanned PDFs load with empty page_content. Without this guard they are
    embedded as blank vectors and can still be returned by retrieval — silent
    corpus pollution.
    """
    assert _drop_empty_pages(blank_docs) == []


def test_real_pages_survive_the_guard(docs):
    assert len(_drop_empty_pages(docs)) == len(docs)


def test_guard_keeps_only_substantive_pages(docs, blank_docs):
    kept = _drop_empty_pages(docs + blank_docs)
    assert len(kept) == len(docs)
    assert all(d.page_content.strip() for d in kept)


def test_whitespace_only_counts_as_blank():
    from langchain_core.documents import Document
    assert _drop_empty_pages([Document(page_content="\n\t   ", metadata={})]) == []


# ---------------------------------------------------------------------------
# chunking
# ---------------------------------------------------------------------------

def test_recursive_chunking_splits_long_documents(docs):
    chunks = chunk_documents(docs, strategy="recursive")
    assert len(chunks) >= len(docs)


def test_chunk_metadata_is_enriched(docs):
    for chunk in chunk_documents(docs, strategy="recursive"):
        assert "chunk_index" in chunk.metadata
        assert "chunk_size" in chunk.metadata
        assert "ingested_at" in chunk.metadata


def test_source_is_normalised_to_filename(docs):
    """Metadata should carry 'fire.pdf', never the full /tmp/... path."""
    sources = {c.metadata["source"] for c in chunk_documents(docs, strategy="recursive")}
    assert sources == {"fire.pdf", "ml.pdf"}
    assert not any("/" in s for s in sources)


def test_chunk_size_metadata_matches_content(docs):
    for chunk in chunk_documents(docs, strategy="recursive"):
        assert chunk.metadata["chunk_size"] == len(chunk.page_content)


def test_unknown_strategy_raises(docs):
    with pytest.raises(ValueError, match="Unknown strategy"):
        chunk_documents(docs, strategy="nonsense")


def test_no_empty_chunks_reach_the_store(docs):
    """
    Regression: SemanticChunker emitted zero-length splits at similarity
    boundaries, which were embedded as blank vectors that retrieval could still
    return. chunk_documents() now filters them for every strategy.
    """
    for strategy in ["recursive", "markdown"]:
        for chunk in chunk_documents(docs, strategy=strategy):
            assert chunk.page_content.strip()


def test_chunk_index_is_contiguous_after_filtering(docs):
    chunks = chunk_documents(docs, strategy="recursive")
    assert [c.metadata["chunk_index"] for c in chunks] == list(range(len(chunks)))


@pytest.mark.slow
def test_semantic_chunking_runs_offline(docs):
    """
    SemanticChunker splits on embedding-similarity shifts. It uses the
    embedding model, never an LLM, so it works with no API key.
    """
    chunks = chunk_documents(docs, strategy="semantic")
    assert chunks and all(c.page_content.strip() for c in chunks)


def test_markdown_chunking_preserves_headers():
    from langchain_core.documents import Document
    md = Document(
        page_content="# Title\n\nIntro text.\n\n## Section\n\nBody text here.",
        metadata={"source": "doc.md"},
    )
    chunks = chunk_documents([md], strategy="markdown")
    assert chunks
    assert any("h1" in c.metadata or "h2" in c.metadata for c in chunks)
