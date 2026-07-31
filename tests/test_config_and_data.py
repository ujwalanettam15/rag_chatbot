"""Configuration coherence, provider wiring, and golden-dataset integrity."""

import json
from pathlib import Path

import pytest

import config

GOLDEN = Path(__file__).resolve().parent.parent / "evaluation" / "golden_dataset.json"
REFUSAL = "I don't have enough information to answer that based on the provided documents."


# ---------------------------------------------------------------------------
# config
# ---------------------------------------------------------------------------

def test_embedding_dims_match_declared_provider():
    expected = {"local": 384, "openai": 1536, "openai-large": 3072}
    assert config.EMBEDDING_DIMS == expected[config.EMBEDDING_PROVIDER]


def test_openrouter_never_used_for_embeddings():
    """OpenRouter serves no embeddings endpoint; only chat completions."""
    assert config.EMBEDDING_PROVIDER in {"local", "openai", "openai-large"}


def test_retrieval_strategy_is_supported():
    assert config.RETRIEVAL_STRATEGY in {"similarity", "mmr", "hybrid"}


def test_score_threshold_is_a_similarity_not_a_distance():
    assert 0.0 <= config.SCORE_THRESHOLD <= 1.0


# ---------------------------------------------------------------------------
# llm factory (construction only — never invoked)
# ---------------------------------------------------------------------------

def test_openrouter_without_key_raises_clearly(monkeypatch):
    from utils import llm as llm_mod
    monkeypatch.setattr(llm_mod, "OPENROUTER_API_KEY", "")
    with pytest.raises(ValueError, match="OPENROUTER_API_KEY"):
        llm_mod.build_llm(provider="openrouter")


def test_openrouter_sends_reasoning_field_explicitly(monkeypatch):
    """
    gpt-oss-20b:free reasons by default, so OMITTING the field leaves it on.
    The field must always be sent for the flag to mean anything.
    """
    from utils import llm as llm_mod
    monkeypatch.setattr(llm_mod, "OPENROUTER_API_KEY", "sk-or-test")
    built = llm_mod.build_llm(provider="openrouter")
    assert "reasoning" in built.extra_body


def test_reasoning_disabled_uses_exclude_not_enabled_false(monkeypatch):
    """
    That endpoint rejects {"enabled": false} with HTTP 400 — reasoning is
    mandatory. false must therefore mean "exclude the trace".
    """
    from utils import llm as llm_mod
    monkeypatch.setattr(llm_mod, "OPENROUTER_API_KEY", "sk-or-test")
    monkeypatch.setattr(llm_mod, "ENABLE_REASONING", False)
    reasoning = llm_mod.build_llm(provider="openrouter").extra_body["reasoning"]
    assert reasoning["enabled"] is True
    assert reasoning["exclude"] is True


def test_model_label_reports_configured_model():
    from utils.llm import model_label
    assert config.LLM_PROVIDER in model_label()


# ---------------------------------------------------------------------------
# golden dataset
# ---------------------------------------------------------------------------

@pytest.fixture(scope="module")
def golden():
    return json.loads(GOLDEN.read_text())


def test_golden_dataset_is_populated(golden):
    assert len(golden) >= 10


def test_every_entry_has_question_and_ground_truth(golden):
    for e in golden:
        assert e.get("question", "").strip()
        assert e.get("ground_truth", "").strip()


def test_no_placeholder_entries_remain(golden):
    assert not [e for e in golden if "REPLACE" in e["question"]]


def test_questions_are_unique(golden):
    qs = [e["question"] for e in golden]
    assert len(qs) == len(set(qs))


def test_has_out_of_scope_probes(golden):
    """The refusal path must be scored, not assumed."""
    assert len([e for e in golden if e["ground_truth"] == REFUSAL]) >= 2


def test_out_of_scope_entries_have_no_source(golden):
    for e in golden:
        if e["ground_truth"] == REFUSAL:
            assert e.get("source_doc") is None


def test_in_scope_entries_cite_a_source(golden):
    for e in golden:
        if e["ground_truth"] != REFUSAL:
            assert e.get("source_doc")


def test_golden_dataset_contains_no_pii(golden):
    """This file is tracked, unlike docs/ — resume PII must not leak into it."""
    import re
    blob = json.dumps(golden)
    assert not re.search(r"\+\d{1,2}-\d{3}-\d{3}-\d{4}", blob)
    assert not re.search(r"[\w.]+@[\w.]+\.\w+", blob)


def test_multiple_documents_are_covered(golden):
    sources = {e["source_doc"] for e in golden if e.get("source_doc")}
    assert len(sources) >= 3
