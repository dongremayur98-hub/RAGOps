"""The embedding cache: every vector Gemini returned, in one SQLite file, so no text is paid twice.

The free tier embeds only 1,000 texts a day. Without a cache, a document that fails part-way
loses the batches already embedded, and every evaluation run embeds the same questions again.

A vector is found by (model, dimensions, SHA-256 of the exact text sent). The text includes its
"title: ... | text: " or "task: search result | query: " prefix, so a chunk and a question with
the same words never share a vector. Only the hash is stored, never the text. Vectors are
64-bit floats packed with the standard library's array module, so they come back exactly.
"""

import hashlib
import sqlite3
from array import array
from contextlib import closing
from pathlib import Path

_CREATE_TABLE_SQL = """
CREATE TABLE IF NOT EXISTS embeddings (
    model TEXT NOT NULL,
    dimensions INTEGER NOT NULL,
    text_sha256 TEXT NOT NULL,
    vector BLOB NOT NULL,
    PRIMARY KEY (model, dimensions, text_sha256)
);
"""


# The cache key of one text: its SHA-256 as hex.
def _text_sha256(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


class EmbeddingCache:
    """Looks up and stores embedding vectors by model, dimensions and text."""

    # Creates the database file, its folder and the table if they don't exist yet.
    def __init__(self, database_path: Path):
        self.database_path = database_path
        self.database_path.parent.mkdir(parents=True, exist_ok=True)
        with closing(self._connect()) as connection, connection:
            connection.executescript(_CREATE_TABLE_SQL)

    # Opens a short-lived connection for one operation, so no connection is shared between
    # threads (Streamlit runs each user session in its own thread).
    def _connect(self) -> sqlite3.Connection:
        return sqlite3.connect(self.database_path)

    # Returns the cached vector of every text that has one; texts without one are left out.
    def get_many(self, model: str, dimensions: int, texts: list[str]) -> dict[str, list[float]]:
        found = {}
        with closing(self._connect()) as connection:
            for text in texts:
                row = connection.execute(
                    "SELECT vector FROM embeddings"
                    " WHERE model = ? AND dimensions = ? AND text_sha256 = ?",
                    [model, dimensions, _text_sha256(text)],
                ).fetchone()
                if row is not None:
                    found[text] = array("d", row[0]).tolist()
        return found

    # Stores one vector per text, in one transaction. A text stored again is replaced.
    def put_many(
        self, model: str, dimensions: int, texts: list[str], vectors: list[list[float]]
    ) -> None:
        rows = []
        for text, vector in zip(texts, vectors, strict=True):
            rows.append([model, dimensions, _text_sha256(text), array("d", vector).tobytes()])
        with closing(self._connect()) as connection, connection:
            connection.executemany(
                "INSERT OR REPLACE INTO embeddings (model, dimensions, text_sha256, vector)"
                " VALUES (?, ?, ?, ?)",
                rows,
            )
