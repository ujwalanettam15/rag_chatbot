"""
Chunking strategies for the RAG ingestion pipeline.

Three strategies:
  recursive  — RecursiveCharacterTextSplitter (default, good for prose)
  semantic   — SemanticChunker (splits on embedding-similarity shifts)
  markdown   — MarkdownHeaderTextSplitter (preserves section structure)
"""

from datetime import UTC, datetime
from pathlib import Path

# langchain 1.x removed langchain.text_splitter; the splitters now live in
# their own package.
from langchain_text_splitters import RecursiveCharacterTextSplitter

from config import CHUNK_OVERLAP, CHUNK_SIZE


def _enrich_metadata(chunks: list) -> list:
    """Add source, chunk_index, chunk_size, and ingested_at to every chunk."""
    ingested_at = datetime.now(UTC).isoformat()
    for i, chunk in enumerate(chunks):
        meta = chunk.metadata
        # Normalize source to filename only
        if "source" in meta:
            meta["source"] = Path(meta["source"]).name
        meta["chunk_index"] = i
        meta["chunk_size"] = len(chunk.page_content)
        meta["ingested_at"] = ingested_at
    return chunks


def chunk_recursive(docs: list) -> list:
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=CHUNK_SIZE,
        chunk_overlap=CHUNK_OVERLAP,
        add_start_index=True,
    )
    chunks = splitter.split_documents(docs)
    return _enrich_metadata(chunks)


def chunk_semantic(docs: list) -> list:
    try:
        from langchain_experimental.text_splitter import SemanticChunker
    except ImportError as exc:
        raise ImportError(
            "langchain-experimental is required for semantic chunking. "
            "Run: pip install langchain-experimental"
        ) from exc

    from utils.embeddings import build_embeddings

    # Semantic chunking splits on embedding-similarity shifts. With
    # EMBEDDING_PROVIDER=local this runs entirely offline — no LLM, no API key.
    splitter = SemanticChunker(build_embeddings())
    chunks = splitter.split_documents(docs)
    return _enrich_metadata(chunks)


def chunk_markdown(docs: list) -> list:
    from langchain_text_splitters import MarkdownHeaderTextSplitter

    headers_to_split_on = [
        ("#",   "h1"),
        ("##",  "h2"),
        ("###", "h3"),
    ]
    splitter = MarkdownHeaderTextSplitter(headers_to_split_on=headers_to_split_on)

    chunks = []
    for doc in docs:
        # MarkdownHeaderTextSplitter works on raw text strings
        splits = splitter.split_text(doc.page_content)
        for split in splits:
            # Merge parent doc metadata with header metadata
            split.metadata = {**doc.metadata, **split.metadata}
            chunks.append(split)

    return _enrich_metadata(chunks)


STRATEGIES = {
    "recursive": chunk_recursive,
    "semantic":  chunk_semantic,
    "markdown":  chunk_markdown,
}


def chunk_documents(docs: list, strategy: str = "recursive") -> list:
    if strategy not in STRATEGIES:
        raise ValueError(f"Unknown strategy '{strategy}'. Choose from: {list(STRATEGIES)}")

    chunks = STRATEGIES[strategy](docs)

    # Drop empty chunks before they reach the embedder. SemanticChunker in
    # particular can emit zero-length splits at similarity boundaries; embedding
    # those stores blank vectors that retrieval can still return. Re-index
    # afterwards so chunk_index stays contiguous.
    non_empty = [c for c in chunks if c.page_content.strip()]
    dropped = len(chunks) - len(non_empty)
    if dropped:
        print(f"  [SKIP] {dropped} empty chunk(s) produced by '{strategy}' strategy")
    for i, chunk in enumerate(non_empty):
        chunk.metadata["chunk_index"] = i

    return non_empty
