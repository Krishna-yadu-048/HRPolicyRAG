"""Rebuilding a collection must remove text that is no longer in the files."""

import pytest
from langchain_core.documents import Document

from hr_assistant import vector_store


def chunk(text: str) -> Document:
    return Document(page_content=text, metadata={"source": "leave_policy.txt", "policy_category": "Leave"})


def stored_texts(name: str) -> set[str]:
    points, _ = vector_store._qdrant_client().scroll(name, limit=100)
    return {p.payload["page_content"] for p in points}


def test_old_policy_text_is_removed(local_search):
    vector_store.build_vector_store([chunk("Leave is 18 days."), chunk("Sick leave is 10 days.")], collection_name="p")
    vector_store.build_vector_store([chunk("Leave is 20 days."), chunk("Sick leave is 10 days.")], collection_name="p")
    assert stored_texts("p") == {"Leave is 20 days.", "Sick leave is 10 days."}


def test_the_version_follows_the_text(local_search):
    vector_store.build_vector_store([chunk("Leave is 18 days.")], collection_name="p")
    first = vector_store.corpus_version("p")
    vector_store.build_vector_store([chunk("Leave is 18 days.")], collection_name="p")
    assert vector_store.corpus_version("p") == first
    vector_store.build_vector_store([chunk("Leave is 20 days.")], collection_name="p")
    assert vector_store.corpus_version("p") not in ("", first)


def test_an_empty_corpus_never_wipes_the_collection(local_search):
    vector_store.build_vector_store([chunk("Leave is 18 days.")], collection_name="p")
    with pytest.raises(ValueError):
        vector_store.build_vector_store([], collection_name="p")
    assert stored_texts("p") == {"Leave is 18 days."}
