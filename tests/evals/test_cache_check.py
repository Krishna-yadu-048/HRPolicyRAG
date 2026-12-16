import json

from evals import cache_check
from hr_assistant.semantic_cache import key_words
from tests.fakes import WordEmbeddings


def test_similarity_alone_and_the_real_rule_are_both_counted():
    strict = cache_check.run(WordEmbeddings(), threshold=1.01)
    assert strict["wrong_hits"] == [] and strict["correct_hits"] == 0
    loose = cache_check.run(WordEmbeddings(), threshold=0.0)
    assert len(loose["wrong_hits_by_similarity_alone"]) == loose["different_pairs"] == 16
    assert loose["correct_hits_by_similarity_alone"] == loose["same_pairs"] == 8


def test_no_listed_pair_can_be_mixed_up_whatever_the_embeddings_say():
    pairs = json.loads(cache_check.PAIRS.read_text(encoding="utf-8"))
    assert [p for p in pairs["different"] if key_words(p[0]) == key_words(p[1])] == []
