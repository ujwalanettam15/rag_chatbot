"""
Cross-encoder reranking.

The original design used Cohere via langchain.retrievers.ContextualCompressionRetriever.
That path had two problems: langchain.retrievers no longer exists (its contents
moved to the legacy langchain_classic package), and Cohere reranking needs a paid
API key, so it could never be exercised or tested here.

This module reranks locally with a sentence-transformers CrossEncoder — no API
key, no network at inference, and testable offline. sentence-transformers is
already a dependency (evaluation/evaluate.py uses it for the NLI check).

A bi-encoder (the embedding model) scores query and document separately, so it
never compares them directly. A cross-encoder reads the pair together and is
markedly better at fine-grained relevance — which is the entire point of a
reranking pass over the top-k candidates.

The Cohere branch is kept behind RERANKER_PROVIDER=cohere for anyone who has a
key, but it now imports from langchain_classic rather than the dead path.
"""

from functools import lru_cache

from langchain_core.callbacks import CallbackManagerForRetrieverRun
from langchain_core.documents import Document
from langchain_core.retrievers import BaseRetriever


@lru_cache(maxsize=2)
def _cross_encoder(model_name: str):
    from sentence_transformers import CrossEncoder
    return CrossEncoder(model_name)


class CrossEncoderRerankRetriever(BaseRetriever):
    """Fetch with a base retriever, then reorder by cross-encoder relevance."""

    base_retriever: BaseRetriever
    model_name: str = "cross-encoder/ms-marco-MiniLM-L-6-v2"
    top_n: int = 5
    fetch_k: int = 20

    def _rerank(self, query: str, docs: list[Document]) -> list[Document]:
        if not docs:
            return []
        model = _cross_encoder(self.model_name)
        scores = model.predict([(query, d.page_content) for d in docs])
        ranked = sorted(zip(docs, scores, strict=True), key=lambda p: p[1], reverse=True)
        out = []
        for doc, score in ranked[: self.top_n]:
            # Copy so the cached store documents aren't mutated in place
            enriched = Document(
                page_content=doc.page_content,
                metadata={**doc.metadata, "rerank_score": round(float(score), 4)},
            )
            out.append(enriched)
        return out

    def _get_relevant_documents(
        self, query: str, *, run_manager: CallbackManagerForRetrieverRun = None
    ) -> list[Document]:
        return self._rerank(query, self.base_retriever.invoke(query))


def wrap_with_reranker(base_retriever, provider: str, top_k: int, cohere_api_key: str = ""):
    """
    Wrap a retriever with the configured reranker.

    provider: "local" (cross-encoder, default) | "cohere" | anything else = no-op
    """
    if provider == "cohere":
        if not cohere_api_key:
            raise ValueError("RERANKER_PROVIDER=cohere but COHERE_API_KEY is empty.")
        # Lives in langchain_classic since langchain 1.x; langchain-cohere must be installed.
        from langchain_classic.retrievers.contextual_compression import (
            ContextualCompressionRetriever,
        )
        from langchain_cohere import CohereRerank

        return ContextualCompressionRetriever(
            base_compressor=CohereRerank(
                model="rerank-english-v3.0", top_n=top_k, cohere_api_key=cohere_api_key
            ),
            base_retriever=base_retriever,
        )

    return CrossEncoderRerankRetriever(base_retriever=base_retriever, top_n=top_k)
