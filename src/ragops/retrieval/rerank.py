"""Reranking (M3.3): a second model re-scores the best candidates against the question.

Embeddings compare a question and a chunk that were encoded separately; a reranker reads the
question and each chunk together, which usually orders them better, at the cost of one more
API call per question. Retrieval finds rerank_candidates chunks, the reranker orders them,
and the best retrieval_top_k are kept.

Only the order changes: each chunk keeps its cosine similarity, so the abstention gate means
the same with or without reranking.

CohereReranker calls Cohere's rerank API with httpx (no SDK). It sends chunk text to Cohere,
so the free-tier rule applies here too: public documents only on a trial key. Any failure
(timeout, HTTP error, a reply that doesn't fit) raises RerankError; RagService then keeps the
original order and records the stage as "rerank_skipped" (blueprint §9.3).
"""

import httpx

COHERE_RERANK_URL = "https://api.cohere.com/v2/rerank"


class RerankError(RuntimeError):
    """The reranker could not order the candidates; the caller keeps the original order."""


class CohereReranker:
    """Orders texts by relevance to a query with Cohere's rerank endpoint."""

    # http_client is injectable so tests can answer requests without the network.
    def __init__(
        self,
        api_key: str,
        model: str,
        timeout_seconds: float,
        http_client: httpx.Client | None = None,
        url: str = COHERE_RERANK_URL,
    ):
        self.model = model
        self.url = url
        self.http_client = http_client or httpx.Client(timeout=timeout_seconds)
        self.headers = {"Authorization": f"Bearer {api_key}", "Content-Type": "application/json"}

    # Returns (position in texts, relevance score) for the top_n most relevant texts, best
    # first. Raises RerankError instead of any network or format error.
    def rerank(self, query: str, texts: list[str], top_n: int) -> list[tuple[int, float]]:
        if not texts:
            return []
        body = {"model": self.model, "query": query, "documents": texts, "top_n": top_n}
        try:
            response = self.http_client.post(self.url, json=body, headers=self.headers)
            response.raise_for_status()
            results = response.json()["results"]
            ranked = []
            for result in results:
                position = int(result["index"])
                if not 0 <= position < len(texts):
                    raise RerankError(f"the reranker returned an unknown index {position}")
                ranked.append((position, float(result["relevance_score"])))
        except RerankError:
            raise
        except (httpx.HTTPError, ValueError, KeyError, TypeError) as error:
            # The class name only: an HTTP error's text can include the request.
            raise RerankError(f"reranking failed: {type(error).__name__}") from error
        return ranked
