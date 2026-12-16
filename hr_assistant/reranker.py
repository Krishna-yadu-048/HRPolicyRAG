"""10 · reranker — re-rank retrieved candidates with Jina's cross-encoder.

Retrieval (08) is fast but rough; the reranker reads the question and each
candidate chunk *together* and re-scores the shortlist.

Cloud mode calls Jina's REST API (https://jina.ai/reranker/). Local mode runs
the same model through FastEmbed.
"""

import math
from functools import lru_cache

import requests

from hr_assistant import config

JINA_RERANK_URL = "https://api.jina.ai/v1/rerank"


@lru_cache(maxsize=1)
def _local_model():
    from fastembed.rerank.cross_encoder import TextCrossEncoder

    return TextCrossEncoder(model_name=config.LOCAL_RERANKER_MODEL)


def _rank_local(query: str, texts: list[str]) -> list[tuple[int, float]]:
    """(index, score) pairs, best first. FastEmbed returns raw model outputs;
    a sigmoid puts them on the 0-1 scale RELEVANCE_THRESHOLD is set on."""
    scores = [1 / (1 + math.exp(-raw)) for raw in _local_model().rerank(query, texts)]
    return sorted(enumerate(scores), key=lambda pair: -pair[1])


def _rank_jina_api(query: str, texts: list[str], top_n: int) -> list[tuple[int, float]]:
    """(index, score) pairs, best first."""
    response = requests.post(
        JINA_RERANK_URL,
        headers={
            "Content-Type": "application/json",
            "Authorization": f"Bearer {config.JINA_API_KEY}",
        },
        json={
            "model": config.RERANKER_MODEL_NAME,
            "query": query,
            "top_n": top_n,
            "documents": texts,
            "return_documents": False,
        },
        timeout=30,
    )
    response.raise_for_status()
    return [(r["index"], r["relevance_score"]) for r in response.json()["results"]]


def rerank_with_scores(query: str, candidates: list, top_n: int = config.TOP_K_RESULTS) -> list[tuple]:
    """Re-rank candidates with Jina, returning (Document, relevance_score)
    pairs — the guarded search tool (hr_assistant/tools.py) uses the scores
    to gate on relevance, not just reorder. candidates is typically a wider
    shortlist (see RERANK_CANDIDATE_K)."""
    if not candidates:
        return []

    texts = [c.page_content for c in candidates]
    ranked = _rank_local(query, texts) if config.IS_LOCAL else _rank_jina_api(query, texts, top_n)
    return [(candidates[index], score) for index, score in ranked[:top_n]]


def rerank(query: str,
    candidates: list,
    top_n: int = config.TOP_K_RESULTS) -> list:
    """Just the re-ordered Documents, no scores. Thin wrapper around
    rerank_with_scores()."""
    return [doc for doc, _score in rerank_with_scores(query, candidates, top_n)]
