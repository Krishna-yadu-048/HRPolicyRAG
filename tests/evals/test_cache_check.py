from evals import cache_check
from tests.fakes import WordEmbeddings


def test_wrong_and_correct_hits_are_counted():
    strict = cache_check.run(WordEmbeddings(), threshold=1.01)
    assert strict["wrong_hits"] == [] and strict["correct_hits"] == 0
    loose = cache_check.run(WordEmbeddings(), threshold=0.0)
    assert len(loose["wrong_hits"]) == loose["different_pairs"] == 16
    assert loose["correct_hits"] == loose["same_pairs"] == 8
