"""A cache of judge results, so re-running an evaluation never pays twice for the same verdict.

The key is everything a verdict depends on (blueprint §8.6): the judge model, the judge
prompt version, the question, the reference answer, the answer's sentences with their
citations, and the sources the answer was given. Change any of them and the judge runs again.
Values are AnswerJudgement JSON. Like the embedding cache, it is one SQLite file under data/.
"""

import hashlib
import json
import sqlite3
from contextlib import closing
from pathlib import Path

from ragops.models import Answer

_CREATE_TABLE_SQL = """
CREATE TABLE IF NOT EXISTS judgements (
    cache_key TEXT PRIMARY KEY,
    judgement_json TEXT NOT NULL
);
"""


# The SHA-256 of everything that decides a verdict, as canonical JSON.
def judge_cache_key(
    judge_model: str, prompt_version: str, question: str, reference_answer: str, answer: Answer
) -> str:
    sentences = [[sentence.text, sentence.source_ids] for sentence in answer.sentences]
    sources = [[chunk.chunk_id, chunk.text] for chunk in answer.sources]
    material = [judge_model, prompt_version, question, reference_answer, sentences, sources]
    return hashlib.sha256(json.dumps(material, ensure_ascii=False).encode()).hexdigest()


class JudgeCache:
    """Stores and finds judge results by cache key, in one SQLite file."""

    def __init__(self, database_path: Path):
        self.database_path = database_path
        self.database_path.parent.mkdir(parents=True, exist_ok=True)
        with closing(sqlite3.connect(self.database_path)) as connection, connection:
            connection.executescript(_CREATE_TABLE_SQL)

    # The stored judgement JSON for this key, or None.
    def get(self, cache_key: str) -> str | None:
        with closing(sqlite3.connect(self.database_path)) as connection:
            row = connection.execute(
                "SELECT judgement_json FROM judgements WHERE cache_key = ?", [cache_key]
            ).fetchone()
        return None if row is None else row[0]

    # Stores (or replaces) a judgement.
    def put(self, cache_key: str, judgement_json: str) -> None:
        with closing(sqlite3.connect(self.database_path)) as connection, connection:
            connection.execute(
                "INSERT OR REPLACE INTO judgements (cache_key, judgement_json) VALUES (?, ?)",
                [cache_key, judgement_json],
            )
