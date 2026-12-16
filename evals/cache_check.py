"""Does the answer cache ever mix up two different questions?

Compares question pairs with the embedding model the app uses. "different"
pairs look alike but have different answers, so a hit there would give
someone a wrong answer. No chat model is called.
"""

import json
from pathlib import Path

import numpy as np

PAIRS = Path(__file__).with_name("cache_pairs.json")
OUTPUT = Path(__file__).with_name("cache_results.json")


def similarity(model, a: str, b: str) -> float:
    x, y = np.asarray(model.embed_query(a)), np.asarray(model.embed_query(b))
    return float(x @ y / (np.linalg.norm(x) * np.linalg.norm(y)))


def run(model, threshold: float) -> dict:
    """Wrong and correct hits under the cache's real rule (similar enough and
    the same key words), and under similarity alone for comparison."""
    from hr_assistant.semantic_cache import key_words

    pairs = json.loads(PAIRS.read_text(encoding="utf-8"))
    scored = {kind: [(round(similarity(model, a, b), 3), a, b) for a, b in rows] for kind, rows in pairs.items()}
    similar = {kind: [row for row in rows if row[0] >= threshold] for kind, rows in scored.items()}
    hits = {kind: [row for row in rows if key_words(row[1]) == key_words(row[2])] for kind, rows in similar.items()}
    return {
        "threshold": threshold,
        "different_pairs": len(scored["different"]),
        "wrong_hits": hits["different"],
        "same_pairs": len(scored["same"]),
        "correct_hits": len(hits["same"]),
        "wrong_hits_by_similarity_alone": similar["different"],
        "correct_hits_by_similarity_alone": len(similar["same"]),
        "most_alike_different_pair": max(s for s, _, _ in scored["different"]),
    }


def main() -> dict:
    from hr_assistant import config
    from hr_assistant.embeddings import get_embeddings_model

    result = run(get_embeddings_model(), config.SEMANTIC_CACHE_THRESHOLD)
    result["embeddings"] = config.LOCAL_EMBEDDING_MODEL if config.IS_LOCAL else config.EMBEDDING_MODEL_NAME
    OUTPUT.write_text(json.dumps(result, indent=1, ensure_ascii=False) + "\n", encoding="utf-8", newline="\n")
    return result
