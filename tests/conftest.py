"""Shared test setup. No test touches the network, a real model or .env:
every key is cleared here, before hr_assistant.config is imported."""

import os

os.environ["PYTHON_DOTENV_DISABLED"] = "1"
for name in (
    "PROJECT_ID", "LOCATION", "GCS_BUCKET_NAME", "JINA_API_KEY", "QDRANT_URL", "QDRANT_API_KEY",
    "GROQ_API_KEY", "LANGSMITH_API_KEY", "APP_MODE", "LLM_PROVIDER", "GUARDRAIL_PROVIDER",
    "DATABASE_URL", "HR_TODAY", "DEMO_MODE", "EMPLOYEE_EMAIL_MAP",
):
    os.environ.pop(name, None)
os.environ["LANGSMITH_TRACING"] = "false"

import pytest  # noqa: E402


@pytest.fixture
def local_search(monkeypatch, tmp_path):
    """Local mode with an empty on-disk Qdrant and the stand-in models."""
    from hr_assistant import config, reranker, semantic_cache, vector_store
    from tests import fakes

    monkeypatch.setattr(config, "LOCAL_DIR", str(tmp_path))
    monkeypatch.setattr(vector_store, "get_embeddings_model", fakes.WordEmbeddings)
    monkeypatch.setattr(semantic_cache, "get_embeddings_model", fakes.WordEmbeddings)
    monkeypatch.setattr(vector_store, "_sparse_model", fakes.WordSparse)
    monkeypatch.setattr(reranker, "_rank_local", fakes.word_rank)
    vector_store._qdrant_client.cache_clear()
    yield
    vector_store._qdrant_client().close()
    vector_store._qdrant_client.cache_clear()


@pytest.fixture
def company(monkeypatch, tmp_path):
    """A fresh copy of the demo company in its own database file."""
    from hr_assistant import approval_flow, config, hr_db, storage

    monkeypatch.setattr(config, "LOCAL_DIR", str(tmp_path))
    def close():
        storage.reset()
        approval_flow.reset()
        hr_db.reset_engine()

    close()
    hr_db.engine()
    yield hr_db
    close()
