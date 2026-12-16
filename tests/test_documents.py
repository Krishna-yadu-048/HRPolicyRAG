"""The policy files, their category labels and the splitter."""

from pathlib import Path

import pytest
from langchain_core.documents import Document

from hr_assistant import config
from hr_assistant.document_loader import extract_audience, extract_policy_category
from hr_assistant.splitter import split_into_chunks

POLICIES = sorted(Path("data").glob("*.txt"))


def test_there_are_ten_policies():
    assert len(POLICIES) == 10


@pytest.mark.parametrize("path", POLICIES, ids=lambda p: p.stem)
def test_every_policy_has_an_allowed_category(path):
    category = extract_policy_category(path.read_text(encoding="utf-8"))
    assert category in config.HR_POLICY_CATEGORIES


def test_only_the_restricted_files_have_an_audience():
    assert {extract_audience(p.read_text(encoding="utf-8")) for p in POLICIES} == {"all"}
    restricted = {p.stem: extract_audience(p.read_text(encoding="utf-8")) for p in Path("data/restricted").glob("*.txt")}
    assert restricted == {"manager_handbook": "manager", "hr_operations_guide": "hr"}


def test_a_misspelled_audience_is_an_error():
    with pytest.raises(ValueError, match="managers"):
        extract_audience("TITLE\nAudience: managers")


def test_noise_files_are_not_hr():
    for path in Path("data/noise").glob("*.txt"):
        assert extract_policy_category(path.read_text(encoding="utf-8")) not in config.HR_POLICY_CATEGORIES


def test_missing_category_is_unknown():
    assert extract_policy_category("Just some text\nwith no label") == "Unknown"


def test_chunks_keep_metadata_and_size():
    doc = Document(page_content="word " * 400, metadata={"source": "a.txt", "policy_category": "Leave"})
    chunks = split_into_chunks([doc])
    assert len(chunks) > 1
    assert all(len(c.page_content) <= config.CHUNK_SIZE for c in chunks)
    assert all(c.metadata["source"] == "a.txt" for c in chunks)
