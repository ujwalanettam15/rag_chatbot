"""
Verify ChromaDB store after ingestion.

Prints:
  - Total chunk count
  - 3 random chunk samples with metadata
  - A test similarity search
"""

import random

from dotenv import load_dotenv
from langchain_chroma import Chroma

from config import CHROMA_PATH, EMBEDDING_DIMS, EMBEDDING_MODEL, EMBEDDING_PROVIDER
from utils.embeddings import build_embeddings as _build_embeddings
from utils.embeddings import store_dimensions

load_dotenv()


def verify():
    print(f"Connecting to ChromaDB at {CHROMA_PATH} ...\n")

    # Fail loudly on a provider/store dimension mismatch. Querying a 384-dim
    # collection with 1536-dim vectors otherwise surfaces as an opaque error
    # deep inside Chroma, or as silently wrong results.
    actual = store_dimensions(CHROMA_PATH)
    if actual is not None and actual != EMBEDDING_DIMS:
        print(f"  [ERROR] Dimension mismatch: store is {actual}-dim but "
              f"EMBEDDING_PROVIDER={EMBEDDING_PROVIDER} produces {EMBEDDING_DIMS}-dim "
              f"({EMBEDDING_MODEL}).")
        print("  Either change EMBEDDING_PROVIDER in .env to match, or re-run "
              "ingest.py to rebuild the store.")
        return

    embeddings = _build_embeddings()
    vectorstore = Chroma(persist_directory=CHROMA_PATH, embedding_function=embeddings)
    collection = vectorstore._collection

    # Total count
    total = collection.count()
    print(f"Total chunks stored: {total}\n")

    if total == 0:
        print("Store is empty — run ingest.py first.")
        return

    # 3 random samples
    all_data = collection.get(include=["documents", "metadatas"])
    sample_size = min(3, total)
    indices = random.sample(range(total), sample_size)

    print(f"--- {sample_size} random chunk samples ---")
    for idx in indices:
        meta = all_data["metadatas"][idx]
        text = all_data["documents"][idx]
        print(f"\n[Chunk #{meta.get('chunk_index', idx)}]")
        print(f"  Source     : {meta.get('source', 'unknown')}")
        print(f"  Page       : {meta.get('page', 'N/A')}")
        print(f"  Size       : {meta.get('chunk_size', len(text))} chars")
        print(f"  Ingested   : {meta.get('ingested_at', 'N/A')}")
        print(f"  Preview    : {text[:200].strip()}...")

    # Similarity search smoke test
    query = "what is this document about?"
    print(f"\n--- Similarity search: '{query}' ---")
    results = vectorstore.similarity_search(query, k=3)
    for i, doc in enumerate(results, 1):
        print(f"\n[Result {i}]")
        print(f"  Source  : {doc.metadata.get('source', 'unknown')}")
        print(f"  Page    : {doc.metadata.get('page', 'N/A')}")
        print(f"  Preview : {doc.page_content[:300].strip()}...")

    print("\nVerification complete — retrieval is working.")


if __name__ == "__main__":
    verify()
