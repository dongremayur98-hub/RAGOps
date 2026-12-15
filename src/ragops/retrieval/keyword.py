"""Keyword search (BM25) over chunk texts, with LlamaIndex's BM25Retriever (ADR-0001).

BM25 scores a chunk by how often the question's words appear in it, how rare those words are
across all chunks, and how long the chunk is. It catches exact codes, names and numbers
("Table 1-1", "Form W-4") that embeddings can blur. Words are lowercased, English stopwords
are dropped from the chunks, and words are stemmed ("deductions" -> "deduct").

This module and ingestion/chunking.py are the only ones that touch LlamaIndex objects:
chunks go in, (chunk id, score) pairs come out.
"""

from llama_index.core.schema import TextNode
from llama_index.retrievers.bm25 import BM25Retriever

from ragops.models import Chunk

# LlamaIndex's default pattern (\w\w+) drops one-character tokens, so "Table 1-1" and
# "Form W-4" lose exactly the parts that identify them. \w+ keeps every letter or digit run.
TOKEN_PATTERN = r"(?u)\b\w+\b"


# Returns up to top_k (chunk id, BM25 score) pairs, best first. Chunks that share no word
# with the question score 0 and are left out, so fusion never gives them a rank.
# Only the chunks passed in are searched: filter by document before calling, which is
# strict, unlike BM25Retriever's own filters (they only zero the scores of other chunks).
# shortcut: builds the index on every call (~0.1-0.5 s for ~2,000 chunks); cache it per
# collection state if latency matters, until P4 replaces it with Postgres full-text search.
def keyword_search(chunks: list[Chunk], question: str, top_k: int) -> list[tuple[str, float]]:
    if not chunks:
        return []
    nodes = []
    for chunk in chunks:
        # No metadata on the node: BM25Retriever would otherwise index it as text too.
        nodes.append(TextNode(id_=chunk.id, text=chunk.text))
    retriever = BM25Retriever.from_defaults(
        nodes=nodes,
        similarity_top_k=min(top_k, len(nodes)),  # more than there are logs a warning
        token_pattern=TOKEN_PATTERN,
    )
    results = []
    for node_with_score in retriever.retrieve(question):
        if node_with_score.score > 0:
            results.append((node_with_score.node.node_id, node_with_score.score))
    return results
