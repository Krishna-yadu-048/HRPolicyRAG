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
    """Wrong and missed hits at the current threshold, and the lowest
    threshold that gives no wrong hits on these pairs."""
    pairs = json.loads(PAIRS.read_text(encoding="utf-8"))
    scored = {kind: [(round(similarity(model, a, b), 3), a, b) for a, b in rows] for kind, rows in pairs.items()}
    closest = max(s for s, _, _ in scored["different"])
    return {
        "threshold": threshold,
        "different_pairs": len(scored["different"]),
        "wrong_hits": [row for row in scored["different"] if row[0] >= threshold],
        "same_pairs": len(scored["same"]),
        "correct_hits": sum(s >= threshold for s, _, _ in scored["same"]),
        "most_alike_different_pair": closest,
    }


def main() -> dict:
    from hr_assistant import config
    from hr_assistant.embeddings import get_embeddings_model

    result = run(get_embeddings_model(), config.SEMANTIC_CACHE_THRESHOLD)
    result["embeddings"] = config.LOCAL_EMBEDDING_MODEL if config.IS_LOCAL else config.EMBEDDING_MODEL_NAME
    OUTPUT.write_text(json.dumps(result, indent=1, ensure_ascii=False) + "\n", encoding="utf-8", newline="\n")
    return result
