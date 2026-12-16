"""Local mode needs one key and no cloud account."""

import pytest

from hr_assistant import config, ingestion, llm, vector_store
from hr_assistant.reranker import rerank_with_scores


def test_default_mode_without_cloud_settings_is_local():
    assert config.IS_LOCAL
    assert config.LLM_PROVIDER == "groq"
    assert config.GUARDRAIL_PROVIDER == "gemini_lite"


def test_only_the_groq_key_is_required(monkeypatch):
    with pytest.raises(ValueError, match="GROQ_API_KEY"):
        config.check_api_keys()
    monkeypatch.setattr(config, "GROQ_API_KEY", "test")
    config.check_api_keys()


def test_cloud_mode_still_requires_the_cloud_settings(monkeypatch):
    monkeypatch.setattr(config, "IS_LOCAL", False)
    monkeypatch.setattr(config, "LLM_PROVIDER", "vertex")
    with pytest.raises(ValueError, match="QDRANT_URL"):
        config.check_api_keys()


def test_groq_is_the_only_model_in_groq_mode(monkeypatch):
    settings = llm._router_settings()
    assert [m["litellm_params"]["model"] for m in settings["model_list"]] == [f"groq/{config.GROQ_MODEL_NAME}"]


def test_vertex_mode_falls_back_to_groq(monkeypatch):
    monkeypatch.setattr(config, "LLM_PROVIDER", "vertex")
    settings = llm._router_settings()
    assert settings["model_list"][0]["litellm_params"]["model"].startswith("vertex_ai/")
    assert settings["fallbacks"] == [{"hr-llm": ["hr-llm-fallback"]}]


def test_local_files_include_every_noise_format():
    assert len(ingestion.load_local_documents()) == 10
    documents = ingestion.load_local_documents(noise=True)
    assert len(documents) == 18
    assert {d.metadata["source"].rsplit(".")[-1] for d in documents} == {"txt", "pdf", "docx", "pptx"}
    assert "Unknown" not in {d.metadata["policy_category"] for d in documents}


def test_ingest_then_search_finds_the_right_policy(local_search):
    ingestion.ingest_noisy_corpus()
    store = vector_store.load_vector_store(config.QDRANT_NOISY_COLLECTION_NAME)
    retriever = vector_store.get_retriever(store, k=12, filter_categories=config.HR_POLICY_CATEGORIES)
    question = "How many days of paid sick leave per calendar year?"
    found = retriever.invoke(question)
    assert {d.metadata["policy_category"] for d in found} <= config.HR_POLICY_CATEGORIES
    best, score = rerank_with_scores(question, found)[0]
    assert best.metadata["source"] == "leave_policy.txt"
    assert 0 <= score <= 1


def test_loading_a_missing_collection_says_what_to_do(local_search):
    with pytest.raises(RuntimeError, match="ingest.py"):
        vector_store.load_vector_store("nothing-here")
