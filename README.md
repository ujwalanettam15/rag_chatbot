# Grounded Document Q&A RAG Pipeline

Ask questions over your PDFs through a LangChain RAG pipeline backed by a
ChromaDB vector database. The retriever has three swappable strategies: dense
similarity search, MMR, and hybrid BM25 plus dense search. An optional local
cross-encoder reranks retrieved passages. A grounding prompt limits answers to
the retrieved text, cites the source document and page, and refuses when the
documents do not support an answer.


```
PDFs ──▶ chunk ──▶ embed ──▶ ChromaDB
                                 │
query ──────────────────────────▶├─▶ retrieve (similarity | MMR | hybrid)
                                 │        │
                                 │        ├─▶ optional cross-encoder rerank
                                 │        ▼
                                 └─▶ prompt + context ──▶ LLM ──▶ answer + sources
```

---

## Quickstart

```bash
python -m venv venv && source venv/bin/activate
pip install -r requirements.txt

cp .env.example .env          # then add your API key (see Configuration)

mkdir -p docs && cp /path/to/your.pdf docs/
python ingest.py              # build the vector store
python verify_store.py        # sanity-check it

uvicorn api:app --port 8000   # terminal 1
streamlit run app.py          # terminal 2 -> http://localhost:8501
```

Or with Docker:

```bash
docker compose up --build     # API :8000, UI :8501
```

---

## Configuration

All settings live in `.env`; see [`.env.example`](.env.example) for the full list.
The three that matter most:

| Variable | Purpose |
|---|---|
| `LLM_PROVIDER` | `openrouter` \| `openai` \| `anthropic` \| `ollama` |
| `EMBEDDING_PROVIDER` | `local` (384d) \| `openai` (1536d) \| `openai-large` (3072d) |
| `RETRIEVAL_STRATEGY` | `mmr` (default) \| `similarity` \| `hybrid` |

## Usage

### Ingestion

```bash
python ingest.py                              # all PDFs in ./docs/
python ingest.py --url https://example.com    # a web page
python ingest.py --strategy semantic          # split on meaning, not characters
python ingest.py --docs ./other --strategy markdown
```

Ingestion is **idempotent** — re-ingesting a file replaces its chunks rather than
duplicating them. Pages with no extractable text (scanned/image-only PDFs) are
skipped with a warning; they need OCR first.

| Strategy | Use when |
|---|---|
| `recursive` | Default. Fixed-size overlapping windows, good for prose. |
| `semantic` | Splits where meaning shifts. Slower, uses embeddings, no LLM. |
| `markdown` | Structured docs — preserves header hierarchy in metadata. |

### API

| Method | Path | Notes |
|---|---|---|
| `GET` | `/health` | Config + store status. Never calls the LLM. |
| `POST` | `/chat` | `{message, session_id?}` → answer + sources |
| `POST` | `/chat/stream` | SSE: `sources` → `token`* → `done` |
| `POST` | `/ingest` | Upload a PDF. No LLM credentials needed. |
| `GET` | `/sessions/{id}/history` | Turns in a conversation |
| `DELETE` | `/sessions/{id}` | Reset a conversation |

```bash
curl -s localhost:8000/health | jq
curl -s localhost:8000/chat -H 'Content-Type: application/json' \
     -d '{"message":"What does the paper conclude?"}' | jq
```

Interactive docs at `/docs`.

Sources returned by `/chat` are the actual `Document` objects the answer was
generated from — not text the model was asked to produce — so citations can be
verified against the excerpt.

### Retrieval strategies

| Strategy | Behaviour |
|---|---|
| `similarity` | Plain cosine top-k, with `SCORE_THRESHOLD` filtering applied. |
| `mmr` | Balances relevance against diversity; avoids near-duplicate chunks. |
| `hybrid` | BM25 + vector, fused with weighted reciprocal rank fusion. Best when queries contain exact terms (names, IDs, jargon). |

Set `USE_RERANKER=true` to add a local cross-encoder pass over the candidates.
It needs no API key and generally improves precision, at some latency cost.

---

## Evaluation

The golden-question run checks whether answers stay grounded in the retrieved
documents and whether the prompt refuses unsupported questions. A local NLI
cross-encoder scores answer sentences against their retrieved source text, and
flagged contradictions are checked by hand. This review needs no additional
LLM API calls.

### What was run

| | |
|---|---|
| Corpus | 32 chunks across 4 PDFs |
| Questions | 24 hand-authored, incl. 3 out-of-scope probes |
| Generation | `openai/gpt-oss-20b:free` via OpenRouter, `temperature=0` |
| Embeddings | `BAAI/bge-small-en-v1.5` (384d, local) |
| Retrieval | MMR — `k=5`, `fetch_k=20`, `lambda_mult=0.7` |
| Date | 2026-07-31 |

### Results

| Metric | Result | How to read it |
|---|---|---|
| Predictions completed | **24 / 24** | No errors, timeouts, or empty answers. |
| Out-of-scope probes refused | **2 confirmed** | Flags 4-5 below *are* the refusal string, firing on two questions the corpus can't answer. |
| Sentences flagged by NLI | **5** | Candidates for human review, *not* a hallucination count. |
| Confirmed hallucinations | **0** | All 5 flags reviewed by hand; all 5 were false positives. |

Spot-checked answers reproduced source figures exactly — the 6,499 / 812 / 813
mushroom split, `Pprop = 1-(1-P)^n`, tree depth 4 with 24 leaves, and the
0.5 / 0.4 / 0.3 slope probabilities — each with the correct document and page
citation.

## Project layout

```
api.py                  FastAPI service
app.py                  Streamlit UI (talks to the API over HTTP)
chain.py                LCEL chains, conversational wrapper, streaming
prompts.py              Grounding prompt with explicit refusal string
retriever.py            Strategies, score thresholding, A/B comparison
ingest.py               Load, chunk, embed, persist (idempotent)
config.py               Environment-driven settings
utils/
  chunking.py           recursive | semantic | markdown
  embeddings.py         Single embedding factory + dimension check
  llm.py                Single LLM factory (4 providers)
  fusion.py             Weighted reciprocal rank fusion
  rerank.py             Local cross-encoder reranking
evaluation/             Golden dataset, RAGAs, NLI hallucination check
tests/                  Pytest suite (no API calls)
```
