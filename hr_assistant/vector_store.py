"""08 · vector_store — store chunk embeddings in Qdrant and search them.

Cloud mode uses Qdrant Cloud; local mode uses Qdrant's on-disk version, which
only one program can open at a time (stop the app before you re-ingest).

Covers retrieval, metadata filtering, and hybrid (dense + sparse) search.

DENSE - vector search
SPARSE - keyword search

Two entry points:
  - build_vector_store(chunks, ...)  — embed + upsert, then delete every chunk
                            that isn't in the new set. Only ingestion (09) calls this.
  - load_vector_store(name)          — connect to an EXISTING collection, no
                            embedding. pipeline / evaluation use this.
"""

import atexit
import hashlib
import os
import time
import uuid
from functools import lru_cache

from langchain_qdrant import FastEmbedSparse, QdrantVectorStore, RetrievalMode
from qdrant_client import QdrantClient
from qdrant_client.models import (
    Distance,
    FieldCondition,
    Filter,
    FilterSelector,
    HasIdCondition,
    MatchAny,
    Modifier,
    PayloadSchemaType,
    SparseVectorParams,
    VectorParams,
)

# langchain doc 
# page contetn and metadata are stored in the payload, 
# and the vector is stored in the vector field.

from hr_assistant import config
from hr_assistant.embeddings import get_embeddings_model


_ID_NAMESPACE = uuid.UUID("5b9c1a1e-8b1a-4f7d-9d5e-2b6a7c9d1e3f")  # fixed, arbitrary
_SPARSE_MODEL = "Qdrant/bm25" #keyword search
_VERSION_TTL_SECONDS = 60
_versions: dict[str, tuple[float, str]] = {}  # collection -> (read at, version)


@lru_cache(maxsize=1)
def _qdrant_client() -> QdrantClient:
    """One client for the process. Local mode needs that: the on-disk store
    is locked by whichever client opened it."""
    if config.IS_LOCAL:
        client = QdrantClient(
            path=os.path.join(config.LOCAL_DIR, "qdrant"),
            force_disable_check_same_thread=True,  # Streamlit answers on several threads
        )
        # Release the file lock while Python still works. Left to the very end,
        # Windows prints a harmless but alarming traceback.
        atexit.register(client.close)
        return client
    return QdrantClient(url=config.QDRANT_URL, api_key=config.QDRANT_API_KEY)


@lru_cache(maxsize=1)
def _sparse_model() -> FastEmbedSparse:
    return FastEmbedSparse(model_name=_SPARSE_MODEL)


def collection_exists(collection_name: str) -> bool:
    """True only if the collection exists AND has at least one point in it."""
    client = _qdrant_client()
    if not client.collection_exists(collection_name):
        return False
    return client.count(collection_name).count > 0


# load our vector store (Qdrant collection) for retrieval, filtering, and hybrid search


def load_vector_store(
    collection_name: str = config.QDRANT_COLLECTION_NAME,
    hybrid: bool = True,
) -> QdrantVectorStore:
    """Connect to an existing Qdrant collection — no embedding, no upsert.

    Raises if the collection isn't there yet; the fix is always to run the
    ingestion pipeline once (`python ingest.py`)."""
    if not collection_exists(collection_name):
        raise RuntimeError(
            f"Qdrant collection '{collection_name}' is missing or empty. "
            f"Run `python ingest.py` once to ingest the corpus."
        )
    if "audience" not in _first_metadata(collection_name):
        # Built before documents had an audience. The role filter would hide
        # every chunk, so say what to do instead.
        raise RuntimeError(
            f"Qdrant collection '{collection_name}' was built by an older version. "
            f"Run `python ingest.py --force` to rebuild it."
        )

    return _open_store(collection_name, hybrid)


def _open_store(collection_name: str, hybrid: bool) -> QdrantVectorStore:
    """A LangChain store on the shared client."""
    kwargs = dict(
        client=_qdrant_client(),
        collection_name=collection_name,
        embedding=get_embeddings_model(),
    )
    if hybrid:
        return QdrantVectorStore(
            **kwargs, sparse_embedding=_sparse_model(), retrieval_mode=RetrievalMode.HYBRID
        )
    return QdrantVectorStore(**kwargs, retrieval_mode=RetrievalMode.DENSE)


def _stable_chunk_id(chunk) -> str:
    """Deterministic point ID from (source, chunk text) — the same chunk
    always maps to the same Qdrant point ID. Without this,
    QdrantVectorStore.from_documents generates a fresh random ID every call,
    so re-running `ingest.py` would INSERT duplicate copies instead of
    overwriting. Changed text gets a new ID, so build_vector_store also
    deletes the chunks it replaces."""
    key = f"{chunk.metadata.get('source', '')}::{chunk.page_content}"
    return str(uuid.uuid5(_ID_NAMESPACE, key))



def _chunks_version(chunks) -> str:
    """A short fingerprint of the corpus: changes when any policy text does."""
    digest = hashlib.sha256()
    for chunk_id in sorted(_stable_chunk_id(c) for c in chunks):
        digest.update(chunk_id.encode())
    return digest.hexdigest()[:12]


def _first_metadata(collection_name: str) -> dict:
    points, _ = _qdrant_client().scroll(collection_name, limit=1, with_payload=True)
    return (points[0].payload or {}).get("metadata", {}) if points else {}


def corpus_version(collection_name: str) -> str:
    """The fingerprint saved with the collection, re-read at most once a
    minute. Empty for a collection built before versions existed."""
    now = time.monotonic()
    read_at, version = _versions.get(collection_name, (0.0, ""))
    if version and now - read_at < _VERSION_TTL_SECONDS:
        return version
    version = _first_metadata(collection_name).get("corpus_version", "")
    _versions[collection_name] = (now, version)
    return version


def _ensure_collection(collection_name: str, hybrid: bool) -> None:
    """Create the collection, or recreate it if the embedding size changed."""
    client = _qdrant_client()
    size = len(get_embeddings_model().embed_query("size"))
    if client.collection_exists(collection_name):
        current = client.get_collection(collection_name).config.params.vectors
        if getattr(current, "size", None) == size:
            return
        client.delete_collection(collection_name)
    client.create_collection(
        collection_name,
        vectors_config=VectorParams(size=size, distance=Distance.COSINE),
        sparse_vectors_config=(
            {QdrantVectorStore.SPARSE_VECTOR_NAME: SparseVectorParams(modifier=Modifier.IDF)} if hybrid else None
        ),
    )


def build_vector_store(chunks, hybrid: bool = True,
        collection_name: str = config.QDRANT_COLLECTION_NAME) -> QdrantVectorStore:
    """Make a Qdrant collection hold exactly these chunks.

    New and changed chunks are written first and outdated ones deleted after,
    so a running app never sees an empty collection.

    hybrid=True (the default, matching load_vector_store) also computes
    sparse (keyword/BM25) vectors — a DENSE-only collection built here
    can't later be opened in hybrid mode. collection_name defaults to the
    clean HR collection; ingestion also builds the mixed
    config.QDRANT_NOISY_COLLECTION_NAME.
    """
    if not chunks:
        raise ValueError("No chunks to store. Refusing to empty the collection.")

    version = _chunks_version(chunks)
    for chunk in chunks:
        chunk.metadata["corpus_version"] = version
    ids = [_stable_chunk_id(c) for c in chunks]

    _ensure_collection(collection_name, hybrid)
    store = _open_store(collection_name, hybrid)
    store.add_documents(chunks, ids=ids)
    store.client.delete(
        collection_name,
        points_selector=FilterSelector(filter=Filter(must_not=[HasIdCondition(has_id=ids)])),
    )
    _versions.pop(collection_name, None)

    # Qdrant Cloud requires a payload index to filter on a field — without
    # this, get_retriever's filter_categories fails with "Index required but
    # not found". Idempotent. The on-disk version has no payload indexes.
    if not config.IS_LOCAL:
        for field in ("metadata.policy_category", "metadata.audience"):
            store.client.create_payload_index(
                collection_name=collection_name, field_name=field, field_schema=PayloadSchemaType.KEYWORD,
            )
    return store


def get_retriever(
    vector_store: QdrantVectorStore,
    k: int = config.TOP_K_RESULTS,
    filter_categories: set[str] | list[str] | None = None,
    audiences: tuple[str, ...] | None = None,
):
    """Turn a vector store into a retriever.

    filter_categories restricts results to an allow-list of policy
    categories — pass a single-element set for one category, or
    config.HR_POLICY_CATEGORIES for the hard scope guardrail in
    hr_assistant/tools.py's guarded search tool. audiences does the same for
    who may read a document (identity.UserContext.audiences).
    """
    search_kwargs = {"k": k}

    conditions = [
        FieldCondition(key=f"metadata.{field}", match=MatchAny(any=sorted(allowed)))
        for field, allowed in (("policy_category", filter_categories), ("audience", audiences))
        if allowed
    ]
    if conditions:
        search_kwargs["filter"] = Filter(must=conditions)

    return vector_store.as_retriever(search_kwargs=search_kwargs)
