# RAG Chatbot

Document question-answering over your own PDFs. Answers are grounded in retrieved
text and cite the source document and page; when the corpus doesn't contain an
answer, the model says so instead of guessing.

Runs **fully offline for everything except answer generation** — embeddings,
retrieval, reranking and chunking are all local, so only the final LLM call needs
credentials.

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

### Two traps worth knowing

**Embedding dimensions must match your existing store.** Switching
`EMBEDDING_PROVIDER` after ingesting breaks retrieval, because a 1536-dim query
vector cannot search a 384-dim collection. `verify_store.py` and `GET /health`
both check this explicitly (`dims_match`). To switch providers, re-run
`python ingest.py` to rebuild the store.

**OpenRouter has no embeddings endpoint.** It serves chat completions only, so
keep `EMBEDDING_PROVIDER=local` when using it. That's the default pairing, and it
means embeddings cost nothing.

### Free local setup (no API key at all)

```bash
ollama serve && ollama pull llama3.2
# .env:
LLM_PROVIDER=ollama
LLM_MODEL=llama3.2
EMBEDDING_PROVIDER=local
```

---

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

### Latest run

Corpus of 32 chunks across 4 documents; 24 golden questions; `openai/gpt-oss-20b:free`
via OpenRouter with local `bge-small` embeddings and MMR retrieval.

| | Result |
|---|---|
| Predictions completed | 24 / 24 |
| NLI sentences flagged | 5 |
| **Confirmed hallucinations** | **0** — all 5 flags were false positives |

Spot-checked answers reproduced source figures exactly: the 6,499 / 812 / 813
mushroom split, `Pprop = 1-(1-P)^n`, tree depth 4 with 24 leaves, and the
0.5 / 0.4 / 0.3 slope probabilities — each with correct document and page
citations.

**Read the NLI flags carefully.** All five were false positives, in two distinct
ways:

- **Three numeric claims** (`99.26%`, the smoothing trend, best-at-`0.0`) match
  ground truth exactly. `nli-deberta-v3-small` is weak at numeric entailment and
  scored them as contradictions with 0.76–0.96 confidence.
- **Two refusal strings** were flagged at 0.80 and 0.94 — on the *correct*
  out-of-scope refusals. Asking an NLI model whether a context entails "I don't
  have enough information" is a category error: a refusal is not a claim about
  the documents. `check_hallucinations()` now skips refusals for this reason.

The lesson generalises: **a flag is a candidate, not a verdict.** Treat this
check as a cheap filter that narrows what a human reads, never as a hallucination
count.

### Running it

```bash
python evaluation/evaluate.py --skip-ragas   # predictions + local NLI check
python evaluation/evaluate.py                # adds RAGAs metrics (many LLM calls)
python retriever.py --ab                     # compare MMR vs hybrid retrieval
```

Results are written to `evaluation/results.json`, including every prediction, the
refusal-behaviour breakdown (out-of-scope refused vs in-scope wrongly refused),
and any NLI flags.

RAGAs metrics — `faithfulness`, `answer_relevancy`, `context_recall`,
`context_precision` — **have not been run yet**; they need several LLM calls per
question, which exceeds a 50-request/day free tier on a 24-question set.

`evaluation/golden_dataset.json` holds 24 hand-authored Q&A pairs, including
out-of-scope probes whose expected answer is the refusal string — so the fallback
path is measured, not assumed.

`--skip-ragas` costs one LLM call per question. Full RAGAs scores four metrics per
question and costs several times that; budget accordingly on metered providers.
The NLI hallucination check runs locally and is always free.

---

## Testing

```
$ pytest -q
68 passed
$ ruff check .
All checks passed!
$ pip check
No broken requirements found.
```

```bash
pytest                      # full suite
pytest -m "not slow"        # skip model-loading tests
```

**No test makes an LLM API call.** Generation is stubbed; chunking, retrieval,
fusion, reranking and schema checks run for real against local embeddings. Tests
marked `store` skip themselves when no `chroma_db` exists, so the suite passes on
a fresh clone.

CI runs lint, `pip check`, the test suite, and a Docker build that must serve
`/health` with no credentials configured.

---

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

---

## Known limitations

- **Sessions are in-process.** A dict in the API process: single worker, lost on
  restart. Use Redis before running multiple workers.
- **CORS is wide open** (`allow_origins=["*"]`) for local development. Restrict it
  before exposing the API.
- **Scanned PDFs need OCR.** They're detected and skipped, not ingested.
- **Cohere reranking is opt-in and untested here.** The default local
  cross-encoder is the supported path; `RERANKER_PROVIDER=cohere` additionally
  requires `pip install langchain-cohere`.
- **RAGAs metrics are unmeasured.** Only the local NLI check and refusal
  behaviour have been evaluated so far; retrieval quality (`context_recall`,
  `context_precision`) is still unquantified.
- **Retrieval favours longer documents.** In a mixed corpus, a résumé-style query
  returned only 2 of 5 chunks from the résumé — denser academic prose scored
  higher on generic phrasing. Metadata filtering per source, or `hybrid`
  retrieval, mitigates this.
- **`langchain` 1.x is required.** Under `langchain-core` 1.x the
  `langchain.retrievers` tree moved to `langchain_classic`; this project depends
  on neither, implementing fusion and reranking directly instead. Keep
  `requirements.txt` version ranges intact — mixing `langchain` 0.3.x with
  `langchain-core` 1.x silently breaks imports.
