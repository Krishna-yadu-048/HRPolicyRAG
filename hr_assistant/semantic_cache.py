"""14 · semantic_cache — a simple in-memory semantic cache.

Embeds each question with the same Jina model used for retrieval, keeps a
*bounded* in-memory list of (embedding, question, answer, timestamp), and
on a new question compares by cosine similarity. 

Above
config.SEMANTIC_CACHE_THRESHOLD -> return the cached answer instantly,
skipping retrieval + rerank + the LLM.

Bounded on purpose (config.SEMANTIC_CACHE_MAX_ENTRIES /
SEMANTIC_CACHE_TTL_SECONDS): a long-lived process shouldn't grow without
limit, and a cached answer shouldn't outlive a policy change + re-ingest.
The oldest entry is evicted once the cache is full; entries older than the
TTL are ignored on lookup (and drop off naturally as new ones arrive).

Three rules keep one person's answer from reaching another wrongly:
  - pipeline.ask() only uses the cache for the FIRST question of a
    conversation. A follow-up like "and in more detail?" means something
    different in every conversation, so it is never looked up or stored.
  - Questions about the user's own situation skip the cache, and an answer is
    stored only if it came from the policy search alone (see is_general_question
    and pipeline.ask).
  - Every entry has a scope: the reader's role, policy version, model and
    prompt. Change any of them and the old answers stop matching.

Wired into hr_assistant/pipeline.py as a wrapper around the agent, not
baked into it — so it's easy to toggle and inspect. In-memory means it's
per-process: every Cloud Run instance keeps its own, and a restart clears
it.
"""

import logging
import re
import time
from collections import deque
from collections.abc import Callable

import numpy as np
from langsmith import traceable

from hr_assistant import config, prompts
from hr_assistant.embeddings import get_embeddings_model

logger = logging.getLogger(__name__)


# Words that make a question about this user, this moment or an action. Wrongly
# skipping the cache only costs one model call, so the list is broad.
_PERSONAL = re.compile(
    r"\d|\b(left|remaining|remain|balance|still|today|tomorrow|yesterday|next|this (week|month)|"
    r"can i|could i|may i|am i|have i|do i have|if i|i want|i need|i'd|i'm|i am|i have|"
    r"my (leave|request|requests|manager|last|notice|balance|days|probation|july|june|own)|"
    r"book|apply|submit|cancel|approve|approved|request|requests|resign|resigned)\b",
    re.IGNORECASE,
)


def is_general_question(question: str) -> bool:
    """True if every user should get the same answer."""
    return _PERSONAL.search(question.replace("\u2019", "'")) is None


class SemanticCache:
    def __init__(
        self,
        threshold: float = config.SEMANTIC_CACHE_THRESHOLD,
        max_entries: int = config.SEMANTIC_CACHE_MAX_ENTRIES,
        ttl_seconds: int = config.SEMANTIC_CACHE_TTL_SECONDS,
        corpus_version: "Callable[[], str] | None" = None,
    ):
        self._corpus_version = corpus_version or (lambda: "")
        self.threshold = threshold
        self.ttl_seconds = ttl_seconds
        self._embeddings_model = get_embeddings_model()
        # deque(maxlen=...) drops the oldest entry automatically on append.
        self._entries: "deque[dict]" = deque(maxlen=max_entries)
        # The (question, raw embedding) most recently computed by lookup(),
        # so a following store() of the same question doesn't re-embed it.
        self._last_embedded: "tuple[str, np.ndarray] | None" = None

    def _embed(self, question: str) -> np.ndarray:
        if self._last_embedded is not None and self._last_embedded[0] == question:
            return self._last_embedded[1]
        vec = np.asarray(self._embeddings_model.embed_query(question), dtype=float)
        self._last_embedded = (question, vec)
        return vec

    def _scope(self, audiences: tuple[str, ...]) -> tuple[str, ...]:
        """What an answer depends on besides the question."""
        return (*audiences, self._corpus_version(), config.active_model_name(), prompts.VERSION)

    def _usable_entries(self, audiences: tuple[str, ...]) -> list[dict]:
        """Entries from the current scope that are not past their TTL
        (ttl_seconds <= 0 disables expiry)."""
        scope = self._scope(audiences)
        cutoff = time.monotonic() - self.ttl_seconds if self.ttl_seconds > 0 else float("-inf")
        return [e for e in self._entries if e["scope"] == scope and e["stored_at"] >= cutoff]

    @traceable(name="semantic_cache_lookup")
    def lookup(self, question: str, audiences: tuple[str, ...] = ("all",)) -> str | None:
        """Return the cached answer for a near-duplicate question from someone
        allowed to read the same documents, or None."""
        entries = self._usable_entries(audiences)
        if not entries:
            logger.info("CACHE MISS (nothing usable stored)")
            return None

        raw = self._embed(question)
        query = raw / (np.linalg.norm(raw) or 1.0)

        # One matrix-vector product instead of a Python loop over entries.
        matrix = np.vstack([e["embedding"] for e in entries])
        row_norms = np.linalg.norm(matrix, axis=1)
        row_norms[row_norms == 0] = 1.0
        scores = (matrix / row_norms[:, None]) @ query

        best_idx = int(np.argmax(scores))
        best_score = float(scores[best_idx])

        if best_score >= self.threshold:
            logger.info("CACHE HIT (similarity=%.3f) — skipping retrieval + LLM", best_score)
            return entries[best_idx]["answer"]

        logger.info("CACHE MISS (best similarity=%.3f)", best_score)
        return None

    def store(self, question: str, answer: str, audiences: tuple[str, ...] = ("all",)) -> None:
        # Reuses lookup()'s embedding when the question matches — see _embed().
        self._entries.append(
            {
                "embedding": self._embed(question),
                "question": question,
                "answer": answer,
                "scope": self._scope(audiences),
                "stored_at": time.monotonic(),
            }
        )
