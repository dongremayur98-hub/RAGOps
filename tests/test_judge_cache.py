"""Tests for the judge-result cache key and store."""

from ragops.evaluation.judge_cache import JudgeCache, judge_cache_key
from ragops.models import Answer, AnswerSentence, RetrievedChunk


def answer(sentence="Leave accrues monthly.", source_text="Leave accrues every month."):
    source = RetrievedChunk("d:1:0", "d", "a.pdf", "A", 1, 0, source_text, 0.9)
    return Answer(True, [AnswerSentence(sentence, ["S1"])], [], [source], None, [], "answer-v1")


def test_key_changes_with_everything_a_verdict_depends_on():
    base = judge_cache_key("judge", "judge-v1", "Q?", "ref", answer())

    assert base == judge_cache_key("judge", "judge-v1", "Q?", "ref", answer())
    assert base != judge_cache_key("other-judge", "judge-v1", "Q?", "ref", answer())
    assert base != judge_cache_key("judge", "judge-v2", "Q?", "ref", answer())
    assert base != judge_cache_key("judge", "judge-v1", "Q?", "other ref", answer())
    assert base != judge_cache_key("judge", "judge-v1", "Q?", "ref", answer(sentence="Other."))
    assert base != judge_cache_key("judge", "judge-v1", "Q?", "ref", answer(source_text="x"))


def test_cache_round_trip_and_persistence(tmp_path):
    path = tmp_path / "judge_cache.sqlite3"
    JudgeCache(path).put("key", '{"faithfulness": 1.0}')

    assert JudgeCache(path).get("key") == '{"faithfulness": 1.0}'
    assert JudgeCache(path).get("missing") is None
