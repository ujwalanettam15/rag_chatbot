"""
FastAPI service for the RAG chatbot — Phase 6.

Endpoints:
  GET  /health                    config + vector store status (never calls the LLM)
  POST /chat                      answer a question, returns answer + real sources
  POST /chat/stream               same, as Server-Sent Events
  GET  /sessions/{id}/history     turns held for a conversation
  DELETE /sessions/{id}           reset a conversation

Run:
  uvicorn api:app --reload --port 8000

Design notes:
  - Everything LLM-touching is built lazily, per request. The server starts and
    /health answers correctly even with no OPENROUTER_API_KEY set, so you can
    boot it before filling in .env. Missing credentials surface as 503 on the
    chat routes, not as an import-time crash.
  - Retrieval happens once per request; the Documents that produced the answer
    are the ones returned as sources (see chain.get_chain_with_sources).
  - Sessions are an in-process dict: single worker, lost on restart. Fine for
    local use, not for multi-worker deployment — swap for Redis if that changes.
"""

import asyncio
import json
import shutil
import tempfile
import uuid
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import StreamingResponse
from pydantic import BaseModel, Field

from utils.embeddings import build_embeddings, store_dimensions

import config
from chain import (
    ConversationalRAGChain,
    format_docs,
    get_chain_with_sources,
    get_llm,
    serialize_sources,
)
from prompts import RAG_PROMPT
from retriever import build_retriever

# ---------------------------------------------------------------------------
# Lazily-built singletons
# ---------------------------------------------------------------------------

_retriever = None
_sessions: dict[str, ConversationalRAGChain] = {}
_sessions_lock = asyncio.Lock()


def _credentials_ready() -> tuple[bool, str]:
    """Check the configured provider has what it needs, without calling it."""
    if config.LLM_PROVIDER == "openrouter" and not config.OPENROUTER_API_KEY.strip():
        return False, "OPENROUTER_API_KEY is empty in .env"
    if config.LLM_PROVIDER == "openai" and not (config.OPENAI_API_KEY or "").strip():
        return False, "OPENAI_API_KEY is empty in .env"
    return True, ""


def _require_credentials():
    ok, reason = _credentials_ready()
    if not ok:
        raise HTTPException(status_code=503, detail=f"LLM not configured: {reason}")


def get_retriever():
    """Retriever is safe to build without LLM credentials (local embeddings)."""
    global _retriever
    if _retriever is None:
        _retriever = build_retriever()
    return _retriever


def _store():
    """Direct Chroma handle for counting/writing, independent of retriever type."""
    from langchain_chroma import Chroma
    return Chroma(
        persist_directory=config.CHROMA_PATH,
        embedding_function=build_embeddings(),
    )


def _reset_retriever():
    """Drop the cached retriever so newly ingested chunks become visible."""
    global _retriever
    _retriever = None


# ---------------------------------------------------------------------------
# Schemas
# ---------------------------------------------------------------------------

class ChatRequest(BaseModel):
    message: str = Field(..., min_length=1, description="User question")
    session_id: str | None = Field(
        None, description="Omit to start a new conversation; reuse to continue one"
    )


class Source(BaseModel):
    source: str
    page: int | None = None
    chunk_index: int | None = None
    excerpt: str


class ChatResponse(BaseModel):
    answer: str
    sources: list[Source]
    session_id: str


# ---------------------------------------------------------------------------
# App
# ---------------------------------------------------------------------------

@asynccontextmanager
async def lifespan(app: FastAPI):
    # Warm the embedding model + vector store so the first chat isn't slow.
    # Deliberately tolerant: a missing store must not stop the server booting.
    try:
        get_retriever()
    except Exception as exc:  # noqa: BLE001
        print(f"[startup] retriever unavailable: {type(exc).__name__}: {exc}")
    yield


app = FastAPI(
    title="RAG Chatbot API",
    version="1.0.0",
    description="Document QA over a local ChromaDB corpus.",
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],  # local dev; restrict before deploying anywhere real
    allow_methods=["*"],
    allow_headers=["*"],
)


# ---------------------------------------------------------------------------
# Health
# ---------------------------------------------------------------------------

@app.get("/health")
def health():
    """Config + store status. Never calls the LLM, so it works with no key."""
    creds_ok, reason = _credentials_ready()

    chunks, store_error = None, None
    try:
        chunks = _store()._collection.count()
    except Exception as exc:  # noqa: BLE001
        store_error = f"{type(exc).__name__}: {exc}"

    store_dims = store_dimensions(config.CHROMA_PATH)

    return {
        "status": "ok" if (creds_ok and chunks) else "degraded",
        "llm": {
            "provider": config.LLM_PROVIDER,
            "model": (
                config.OPENROUTER_MODEL
                if config.LLM_PROVIDER == "openrouter"
                else config.LLM_MODEL
            ),
            "credentials_present": creds_ok,
            "detail": reason or None,
        },
        "embeddings": {
            "provider": config.EMBEDDING_PROVIDER,
            "model": config.EMBEDDING_MODEL,
            "dims": config.EMBEDDING_DIMS,
        },
        "retrieval": {
            "strategy": config.RETRIEVAL_STRATEGY,
            "top_k": config.TOP_K,
        },
        "store": {
            "chunks": chunks,
            "path": config.CHROMA_PATH,
            "dims": store_dims,
            # A mismatch here means retrieval is broken even though both halves
            # look individually fine.
            "dims_match": store_dims is None or store_dims == config.EMBEDDING_DIMS,
            "error": store_error,
        },
        "sessions": len(_sessions),
    }


# ---------------------------------------------------------------------------
# Ingestion
# ---------------------------------------------------------------------------

@app.post("/ingest")
async def ingest_upload(file: UploadFile = File(...), strategy: str = "recursive"):
    """
    Upload a PDF and add it to the vector store.

    Needs no LLM credentials — embeddings are local. Re-uploading the same
    filename replaces its chunks rather than duplicating them, because
    ingest.ingest() deletes existing chunks for that source first.
    """
    if not (file.filename or "").lower().endswith(".pdf"):
        raise HTTPException(status_code=400, detail="Only .pdf uploads are supported.")

    tmpdir = Path(tempfile.mkdtemp(prefix="rag_upload_"))
    try:
        target = tmpdir / Path(file.filename).name
        with target.open("wb") as fh:
            shutil.copyfileobj(file.file, fh)

        from ingest import ingest

        before = _store()._collection.count()
        result = await asyncio.to_thread(ingest, str(tmpdir), None, strategy)
        if result is None:
            raise HTTPException(
                status_code=422,
                detail="No extractable text found — the PDF is likely scanned images and needs OCR.",
            )
        after = _store()._collection.count()
        _reset_retriever()

        return {
            "filename": Path(file.filename).name,
            "strategy": strategy,
            "chunks_added": after - before,
            "total_chunks": after,
        }
    finally:
        shutil.rmtree(tmpdir, ignore_errors=True)


# ---------------------------------------------------------------------------
# Chat
# ---------------------------------------------------------------------------

async def _get_session(session_id: str | None) -> tuple[str, ConversationalRAGChain]:
    async with _sessions_lock:
        if session_id and session_id in _sessions:
            return session_id, _sessions[session_id]
        new_id = session_id or uuid.uuid4().hex
        _sessions[new_id] = ConversationalRAGChain(with_sources=True)
        return new_id, _sessions[new_id]


@app.post("/chat", response_model=ChatResponse)
async def chat(req: ChatRequest):
    _require_credentials()
    session_id, conv = await _get_session(req.session_id)

    try:
        result = await asyncio.to_thread(conv.invoke, req.message)
    except Exception as exc:  # noqa: BLE001
        raise HTTPException(status_code=502, detail=_upstream_detail(exc)) from exc

    return ChatResponse(
        answer=result["answer"],
        sources=serialize_sources(result["sources"]),
        session_id=session_id,
    )


@app.post("/chat/stream")
async def chat_stream(req: ChatRequest):
    """
    SSE stream. Event order:
      sources -> token* -> done      (or a single error event)

    Sources are emitted first: retrieval completes before generation starts, so
    the client can render citations while tokens are still arriving.
    """
    _require_credentials()
    session_id, conv = await _get_session(req.session_id)

    async def events():
        try:
            standalone = await asyncio.to_thread(conv.condense, req.message)
            docs = await asyncio.to_thread(get_retriever().invoke, standalone)

            yield _sse("sources", {
                "session_id": session_id,
                "sources": serialize_sources(docs),
            })

            answer_chain = RAG_PROMPT | get_llm(streaming=True)
            payload = {"context": format_docs(docs), "question": standalone}

            parts: list[str] = []
            async for chunk in answer_chain.astream(payload):
                text = getattr(chunk, "content", "") or ""
                if text:
                    parts.append(text)
                    yield _sse("token", {"text": text})

            answer = "".join(parts)
            conv.history.append((req.message, answer))
            yield _sse("done", {"answer": answer, "session_id": session_id})

        except Exception as exc:  # noqa: BLE001
            yield _sse("error", {"detail": _upstream_detail(exc)})

    return StreamingResponse(
        events(),
        media_type="text/event-stream",
        headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
    )


def _sse(event: str, data: dict) -> str:
    return f"event: {event}\ndata: {json.dumps(data)}\n\n"


def _upstream_detail(exc: Exception) -> str:
    """Surface useful upstream failures (429 quota, 401 key) to the caller."""
    text = str(exc)
    if "429" in text:
        return "Upstream rate limit reached (OpenRouter free tier is 50 requests/day)."
    if "401" in text:
        return "Upstream rejected the API key."
    return f"{type(exc).__name__}: {text[:300]}"


# ---------------------------------------------------------------------------
# Sessions
# ---------------------------------------------------------------------------

@app.get("/sessions/{session_id}/history")
async def history(session_id: str):
    conv = _sessions.get(session_id)
    if conv is None:
        raise HTTPException(status_code=404, detail="Unknown session_id")
    return {
        "session_id": session_id,
        "turns": [{"question": q, "answer": a} for q, a in conv.history],
    }


@app.delete("/sessions/{session_id}")
async def clear_session(session_id: str):
    async with _sessions_lock:
        if _sessions.pop(session_id, None) is None:
            raise HTTPException(status_code=404, detail="Unknown session_id")
    return {"session_id": session_id, "cleared": True}


if __name__ == "__main__":
    import uvicorn

    uvicorn.run("api:app", host="127.0.0.1", port=8000, reload=True)
