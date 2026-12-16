"""07 · embeddings — turn text into vectors using Jina.

Cloud mode calls Jina's API with a plain key (JINA_API_KEY), not GCP's
ADC-based auth — a deliberate multi-vendor choice. Local mode runs the same
model on this machine through FastEmbed, so no key is needed.
"""

from functools import lru_cache

from langchain_community.embeddings import JinaEmbeddings
from langchain_core.embeddings import Embeddings

from hr_assistant import config


class LocalEmbeddings(Embeddings):
    """jina-embeddings-v2-base-en through FastEmbed (ONNX, runs on a CPU)."""

    def __init__(self, model_name: str):
        from fastembed import TextEmbedding

        self._model = TextEmbedding(model_name=model_name)

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        return [vector.tolist() for vector in self._model.embed(texts)]

    def embed_query(self, text: str) -> list[float]:
        return self.embed_documents([text])[0]


@lru_cache(maxsize=1)
def get_embeddings_model() -> Embeddings:
    """One embeddings model for the process."""
    if config.IS_LOCAL:
        return LocalEmbeddings(config.LOCAL_EMBEDDING_MODEL)
    return JinaEmbeddings(
        jina_api_key=config.JINA_API_KEY,
        model_name=config.EMBEDDING_MODEL_NAME,
    )
