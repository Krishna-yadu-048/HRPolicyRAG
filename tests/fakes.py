"""Stand-ins for the models, so tests run offline in milliseconds."""

import hashlib
import math
import re

from langchain_core.embeddings import Embeddings
from langchain_qdrant.sparse_embeddings import SparseEmbeddings, SparseVector

_SIZE = 256


def _words(text: str) -> list[str]:
    return re.findall(r"[a-z0-9]+", text.lower())


def _bucket(word: str) -> int:
    return int(hashlib.md5(word.encode()).hexdigest()[:8], 16) % _SIZE


class WordEmbeddings(Embeddings):
    """Texts that share words get similar vectors. Enough to find a policy."""

    def embed_query(self, text: str) -> list[float]:
        vector = [0.0] * _SIZE
        for word in _words(text):
            vector[_bucket(word)] += 1.0
        norm = math.sqrt(sum(v * v for v in vector)) or 1.0
        return [v / norm for v in vector]

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        return [self.embed_query(t) for t in texts]


class WordSparse(SparseEmbeddings):
    def embed_query(self, text: str) -> SparseVector:
        indices = sorted({_bucket(w) for w in _words(text)})
        return SparseVector(indices=indices, values=[1.0] * len(indices))

    def embed_documents(self, texts: list[str]) -> list[SparseVector]:
        return [self.embed_query(t) for t in texts]


def word_rank(query: str, texts: list[str]) -> list[tuple[int, float]]:
    """Rerank by the share of the question's longer words found in the text."""
    wanted = {w for w in _words(query) if len(w) > 3}
    scores = [(i, len(wanted & set(_words(t))) / (len(wanted) or 1)) for i, t in enumerate(texts)]
    return sorted(scores, key=lambda pair: -pair[1])
