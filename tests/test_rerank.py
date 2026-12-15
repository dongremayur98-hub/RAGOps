"""Tests for the Cohere reranker client, answered by httpx's MockTransport (no network)."""

import json

import httpx
import pytest

from ragops.retrieval.rerank import CohereReranker, RerankError


def reranker(handler):
    client = httpx.Client(transport=httpx.MockTransport(handler))
    return CohereReranker("test-key", "rerank-test", 5.0, http_client=client)


def test_request_carries_model_query_texts_and_key_and_results_come_back_best_first():
    seen = {}

    def handler(request):
        seen["body"] = json.loads(request.content)
        seen["auth"] = request.headers["Authorization"]
        results = [{"index": 2, "relevance_score": 0.9}, {"index": 0, "relevance_score": 0.4}]
        return httpx.Response(200, json={"results": results})

    ranked = reranker(handler).rerank("leave?", ["a", "b", "c"], 2)

    assert ranked == [(2, 0.9), (0, 0.4)]
    assert seen["body"] == {
        "model": "rerank-test",
        "query": "leave?",
        "documents": ["a", "b", "c"],
        "top_n": 2,
    }
    assert seen["auth"] == "Bearer test-key"


def test_no_texts_means_no_request():
    def handler(request):
        raise AssertionError("no request expected")

    assert reranker(handler).rerank("q", [], 3) == []


@pytest.mark.parametrize(
    "handler",
    [
        lambda request: httpx.Response(500, json={"message": "down"}),
        lambda request: httpx.Response(429, json={"message": "slow down"}),
        lambda request: httpx.Response(200, text="not json"),
        lambda request: httpx.Response(200, json={"unexpected": []}),
        lambda request: httpx.Response(200, json={"results": [{"index": 7, "relevance_score": 1}]}),
    ],
    ids=["server-error", "rate-limited", "not-json", "no-results", "unknown-index"],
)
def test_every_failure_becomes_a_rerank_error(handler):
    with pytest.raises(RerankError):
        reranker(handler).rerank("q", ["a", "b"], 2)


def test_a_timeout_becomes_a_rerank_error_without_the_request_text():
    def handler(request):
        raise httpx.ReadTimeout("timed out", request=request)

    with pytest.raises(RerankError) as raised:
        reranker(handler).rerank("secret question", ["a"], 1)
    assert "secret question" not in str(raised.value)
