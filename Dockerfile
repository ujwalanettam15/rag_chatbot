# Single image serving both the API and the Streamlit UI; docker-compose runs
# one container per process so they scale and restart independently.

FROM python:3.11-slim AS base

ENV PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    PIP_NO_CACHE_DIR=1 \
    HF_HOME=/home/app/.cache/huggingface

WORKDIR /app

# Requirements first so the dependency layer caches independently of source
# changes — torch and sentence-transformers are slow to install.
COPY requirements.txt .
RUN pip install --upgrade pip && pip install -r requirements.txt

# Non-root: the app only ever writes to chroma_db/ and the HF cache.
RUN useradd --create-home --uid 1000 app
COPY --chown=app:app . .
USER app

# Bake the embedding model into the image. Without this the first request pays
# a multi-hundred-MB download, and an air-gapped container fails outright.
RUN python -c "from langchain_huggingface import HuggingFaceEmbeddings; \
    HuggingFaceEmbeddings(model_name='BAAI/bge-small-en-v1.5')"

EXPOSE 8000 8501

HEALTHCHECK --interval=30s --timeout=10s --start-period=40s --retries=3 \
    CMD python -c "import urllib.request,sys; \
    sys.exit(0 if urllib.request.urlopen('http://127.0.0.1:8000/health', timeout=5).status==200 else 1)"

CMD ["uvicorn", "api:app", "--host", "0.0.0.0", "--port", "8000"]
