"""
Shared pytest fixtures.

Design rule: no test in this suite may make an LLM API call. Generation is
mocked or skipped; everything else (chunking, retrieval, fusion, reranking,
schema) runs for real on local embeddings, so the suite is free to run and
works offline in CI.
"""

import sys
from pathlib import Path

import pytest
from langchain_core.documents import Document
from langchain_core.retrievers import BaseRetriever

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import config  # noqa: E402

# Markers are declared in pytest.ini (a pytest_configure hook here would need
# its argument named `config`, which collides with the imported config module).


@pytest.fixture(scope="session")
def store_available() -> bool:
    from utils.embeddings import store_dimensions
    return store_dimensions(config.CHROMA_PATH) is not None


@pytest.fixture(autouse=True)
def _skip_without_store(request, store_available):
    """Skip @pytest.mark.store tests when no vector store has been built."""
    if request.node.get_closest_marker("store") and not store_available:
        pytest.skip("no chroma_db — run `python ingest.py` first")


# ---------------------------------------------------------------------------
# Data fixtures
# ---------------------------------------------------------------------------

@pytest.fixture
def docs() -> list[Document]:
    return [
        Document(
            page_content="Fire spreads faster uphill. " * 30,
            metadata={"source": "/tmp/fire.pdf", "page": 0},
        ),
        Document(
            page_content="Naive Bayes uses frequency counting. " * 30,
            metadata={"source": "/tmp/ml.pdf", "page": 1},
        ),
    ]


@pytest.fixture
def blank_docs() -> list[Document]:
    """What a scanned, image-only PDF yields from PyPDFLoader."""
    return [
        Document(page_content="", metadata={"source": "/tmp/scan.pdf", "page": 0}),
        Document(page_content="   \n  ", metadata={"source": "/tmp/scan.pdf", "page": 1}),
    ]


class FakeRetriever(BaseRetriever):
    """
    Returns a fixed ranked list, so fusion logic is tested in isolation.

    Must genuinely subclass BaseRetriever: WeightedRRFRetriever is a pydantic
    model that validates `retrievers: list[BaseRetriever]`.
    """

    contents: list[str] = []

    def _get_relevant_documents(self, query: str, *, run_manager=None) -> list[Document]:
        return [
            Document(page_content=c, metadata={"source": "fake.pdf"})
            for c in self.contents
        ]


@pytest.fixture
def fake_retriever_cls():
    return FakeRetriever
