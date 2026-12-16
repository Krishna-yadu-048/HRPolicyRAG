"""Manager and HR documents never reach anyone else."""

import pytest
from langchain_core.documents import Document

from hr_assistant import config, ingestion, vector_store
from hr_assistant.identity import GUEST, UserContext
from hr_assistant.semantic_cache import SemanticCache

QUESTION = "probation review scoring average confirmation extension"


@pytest.fixture
def search(local_search):
    ingestion.ingest_hr_policies()
    store = vector_store.load_vector_store(config.QDRANT_COLLECTION_NAME)

    def run(user, question=QUESTION):
        retriever = vector_store.get_retriever(
            store, k=80, filter_categories=config.HR_POLICY_CATEGORIES, audiences=user.audiences)
        return {d.metadata["source"] for d in retriever.invoke(question)}

    return run


@pytest.mark.parametrize(("role", "handbook", "hr_guide"), [
    ("employee", False, False), ("manager", True, False), ("hr", True, True), ("guest", False, False), ("admin", False, False),
])
def test_each_role_sees_only_its_documents(search, role, handbook, hr_guide):
    # k covers the whole collection, so a missing document was filtered out.
    sources = search(UserContext("E000", role))
    assert len(sources) == 10 + handbook + hr_guide
    assert ("manager_handbook.txt" in sources) is handbook
    assert ("hr_operations_guide.txt" in sources) is hr_guide


def test_a_guest_sees_public_policies_only():
    assert GUEST.audiences == ("all",)


def test_a_manager_answer_is_not_cached_for_employees(local_search):
    cache = SemanticCache()
    cache.store("How is probation scored?", "An average of 3.5.", ("all", "manager"))
    assert cache.lookup("How is probation scored?", ("all",)) is None
    assert cache.lookup("How is probation scored?", ("all", "manager")) is not None


def test_a_collection_without_audiences_asks_for_a_rebuild(local_search):
    old = Document(page_content="Leave is 18 days.", metadata={"source": "a.txt", "policy_category": "Leave"})
    vector_store.build_vector_store([old], collection_name="old")
    with pytest.raises(RuntimeError, match="--force"):
        vector_store.load_vector_store("old")
