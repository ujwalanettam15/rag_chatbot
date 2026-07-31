"""
Streamlit chat UI for the RAG chatbot — Phase 6.

Talks to the FastAPI service over HTTP rather than importing the chain, so the
API stays the single place where retrieval and generation happen.

Run (two terminals):
  uvicorn api:app --port 8000
  streamlit run app.py
"""

import json
import os

import requests
import streamlit as st

API_URL = os.getenv("API_URL", "http://127.0.0.1:8000")

st.set_page_config(page_title="RAG Chatbot", page_icon="📄", layout="centered")


# ---------------------------------------------------------------------------
# Sidebar — live service status
# ---------------------------------------------------------------------------

def render_status():
    st.sidebar.header("Service")
    try:
        health = requests.get(f"{API_URL}/health", timeout=10).json()
    except Exception as exc:  # noqa: BLE001
        st.sidebar.error(f"API unreachable at {API_URL}")
        st.sidebar.caption(f"{type(exc).__name__}: {exc}")
        st.sidebar.code("uvicorn api:app --port 8000", language="bash")
        return False

    ok = health.get("status") == "ok"
    (st.sidebar.success if ok else st.sidebar.warning)(health.get("status", "unknown"))

    llm = health.get("llm", {})
    st.sidebar.caption(f"**LLM** {llm.get('provider')} / {llm.get('model')}")
    if not llm.get("credentials_present"):
        st.sidebar.error(llm.get("detail") or "No API key configured")

    emb = health.get("embeddings", {})
    st.sidebar.caption(f"**Embeddings** {emb.get('provider')} ({emb.get('dims')}d)")

    store = health.get("store", {})
    st.sidebar.caption(f"**Store** {store.get('chunks')} chunks")
    if store.get("error"):
        st.sidebar.error(store["error"])

    ret = health.get("retrieval", {})
    st.sidebar.caption(f"**Retrieval** {ret.get('strategy')}, k={ret.get('top_k')}")
    return True


# ---------------------------------------------------------------------------
# Streaming client
# ---------------------------------------------------------------------------

def stream_answer(message: str, session_id: str | None):
    """Yield ('sources'|'token'|'done'|'error', payload) from the SSE endpoint."""
    with requests.post(
        f"{API_URL}/chat/stream",
        json={"message": message, "session_id": session_id},
        stream=True,
        timeout=300,
    ) as resp:
        if resp.status_code != 200:
            try:
                detail = resp.json().get("detail", resp.text)
            except Exception:  # noqa: BLE001
                detail = resp.text
            yield "error", {"detail": f"HTTP {resp.status_code}: {detail}"}
            return

        event = None
        for raw in resp.iter_lines(decode_unicode=True):
            if raw is None or raw == "":
                continue
            if raw.startswith("event: "):
                event = raw[len("event: "):].strip()
            elif raw.startswith("data: "):
                yield event, json.loads(raw[len("data: "):])


def render_sources(sources: list[dict]):
    if not sources:
        return
    with st.expander(f"Sources ({len(sources)})"):
        for i, s in enumerate(sources, 1):
            page = s.get("page")
            label = s.get("source", "unknown")
            st.markdown(f"**[{i}] {label}**" + (f" — p.{page}" if page is not None else ""))
            st.caption(s.get("excerpt", ""))


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

st.title("📄 RAG Chatbot")
st.caption("Answers are grounded in the ingested documents, with citations.")

api_up = render_status()

if st.sidebar.button("New conversation"):
    sid = st.session_state.get("session_id")
    if sid:
        try:
            requests.delete(f"{API_URL}/sessions/{sid}", timeout=10)
        except Exception:  # noqa: BLE001
            pass
    st.session_state.session_id = None
    st.session_state.messages = []
    st.rerun()

st.session_state.setdefault("messages", [])
st.session_state.setdefault("session_id", None)

for msg in st.session_state.messages:
    with st.chat_message(msg["role"]):
        st.markdown(msg["content"])
        if msg.get("sources"):
            render_sources(msg["sources"])

if prompt := st.chat_input("Ask about the documents...", disabled=not api_up):
    st.session_state.messages.append({"role": "user", "content": prompt})
    with st.chat_message("user"):
        st.markdown(prompt)

    with st.chat_message("assistant"):
        placeholder = st.empty()
        sources: list[dict] = []
        parts: list[str] = []
        failed = None

        for event, data in stream_answer(prompt, st.session_state.session_id):
            if event == "sources":
                sources = data.get("sources", [])
                st.session_state.session_id = data.get("session_id")
            elif event == "token":
                parts.append(data.get("text", ""))
                placeholder.markdown("".join(parts) + "▌")
            elif event == "done":
                st.session_state.session_id = data.get("session_id")
            elif event == "error":
                failed = data.get("detail", "unknown error")

        if failed:
            placeholder.empty()
            st.error(failed)
            st.session_state.messages.append(
                {"role": "assistant", "content": f"*Error: {failed}*"}
            )
        else:
            answer = "".join(parts)
            placeholder.markdown(answer)
            render_sources(sources)
            st.session_state.messages.append(
                {"role": "assistant", "content": answer, "sources": sources}
            )
