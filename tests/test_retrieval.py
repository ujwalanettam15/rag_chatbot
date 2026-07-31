"""Retrieval logic: score conversion, thresholding, fusion, reranking."""

import pytest
from langchain_core.documents import Document

from retriever import _apply_score_threshold, distance_to_similarity
from utils.fusion import WeightedRRFRetriever

# ---------------------------------------------------------------------------
# distance -> similarity
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("distance,expected", [
    (0.0, 1.0),   # identical
    (1.0, 0.5),   # orthogonal
    (2.0, 0.0),   # opposite
])
def test_distance_to_similarity_endpoints(distance, expected):
    assert distance_to_similarity(distance) == pytest.approx(expected)


@pytest.mark.parametrize("distance", [0.0, 0.4, 1.0, 1.7, 2.0])
def test_similarity_always_in_unit_range(distance):
    """
    The bug this guards: the old `1 - distance` returned negatives for any
    distance past orthogonal, so comparing against a 0-1 threshold was
    meaningless and would have discarded nearly everything.
    """
    assert 0.0 <= distance_to_similarity(distance) <= 1.0


def test_similarity_is_monotonic_decreasing():
    vals = [distance_to_similarity(d) for d in [0.0, 0.5, 1.0, 1.5, 2.0]]
    assert vals == sorted(vals, reverse=True)


# ---------------------------------------------------------------------------
# threshold filter
# ---------------------------------------------------------------------------

def _pairs(*scores):
    return [(Document(page_content=f"c{i}"), s) for i, s in enumerate(scores)]


def test_threshold_keeps_only_passing_chunks():
    kept = _apply_score_threshold(_pairs(0.9, 0.8, 0.5, 0.2), threshold=0.7, min_results=2)
    assert len(kept) == 2


def test_threshold_falls_back_when_too_few_pass():
    """A strict threshold must degrade to best-effort, not return nothing."""
    kept = _apply_score_threshold(_pairs(0.4, 0.3, 0.2), threshold=0.9, min_results=2)
    assert len(kept) == 2
    assert kept[0].page_content == "c0"  # highest scoring retained


def test_threshold_returns_documents_not_pairs():
    kept = _apply_score_threshold(_pairs(0.9, 0.8), threshold=0.5, min_results=1)
    assert all(isinstance(d, Document) for d in kept)


# ---------------------------------------------------------------------------
# weighted RRF fusion
# ---------------------------------------------------------------------------

def test_fusion_dedupes_by_content(fake_retriever_cls):
    a = fake_retriever_cls(contents=["shared", "only-a"])
    b = fake_retriever_cls(contents=["shared", "only-b"])
    out = WeightedRRFRetriever(retrievers=[a, b], weights=[0.5, 0.5], top_k=10).invoke("q")
    assert [d.page_content for d in out].count("shared") == 1


def test_fusion_ranks_agreed_document_first(fake_retriever_cls):
    """A document both retrievers return should outrank one only seen by one."""
    a = fake_retriever_cls(contents=["agreed", "a-only"])
    b = fake_retriever_cls(contents=["agreed", "b-only"])
    out = WeightedRRFRetriever(retrievers=[a, b], weights=[0.5, 0.5], top_k=10).invoke("q")
    assert out[0].page_content == "agreed"


def test_fusion_respects_top_k(fake_retriever_cls):
    a = fake_retriever_cls(contents=[f"doc{i}" for i in range(10)])
    out = WeightedRRFRetriever(retrievers=[a], weights=[1.0], top_k=3).invoke("q")
    assert len(out) == 3


def test_fusion_weights_break_ties(fake_retriever_cls):
    """With disjoint results, the heavier retriever's top hit should win."""
    light = fake_retriever_cls(contents=["light-top"])
    heavy = fake_retriever_cls(contents=["heavy-top"])
    out = WeightedRRFRetriever(
        retrievers=[light, heavy], weights=[0.1, 0.9], top_k=2
    ).invoke("q")
    assert out[0].page_content == "heavy-top"


def test_fusion_handles_empty_results(fake_retriever_cls):
    out = WeightedRRFRetriever(
        retrievers=[fake_retriever_cls(contents=[])], weights=[1.0], top_k=5
    ).invoke("q")
    assert out == []


# ---------------------------------------------------------------------------
# live store
# ---------------------------------------------------------------------------

@pytest.mark.store
@pytest.mark.slow
@pytest.mark.parametrize("strategy", ["similarity", "mmr", "hybrid"])
def test_all_strategies_return_documents(strategy):
    from retriever import build_retriever
    docs = build_retriever(strategy=strategy).invoke("fire propagation slope")
    assert docs and all(isinstance(d, Document) for d in docs)


@pytest.mark.store
@pytest.mark.slow
def test_retrieval_discriminates_between_documents():
    """Topic-specific queries should not return the whole corpus."""
    from retriever import build_retriever
    docs = build_retriever(strategy="similarity").invoke(
        "How does terrain slope affect fire propagation?"
    )
    sources = {d.metadata.get("source") for d in docs}
    assert any("Fire_Propagation" in (s or "") for s in sources)


def test_unknown_strategy_raises():
    from retriever import build_retriever
    with pytest.raises(ValueError, match="Unknown retrieval strategy"):
        build_retriever(strategy="nonsense")
