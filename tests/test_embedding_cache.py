"""Tests for the embedding cache: a SQLite file of vectors keyed by model, dimensions and text."""

from ragops.storage.embedding_cache import EmbeddingCache

MODEL = "gemini-embedding-2"


def test_unknown_texts_are_misses(tmp_path):
    cache = EmbeddingCache(tmp_path / "cache.sqlite3")

    assert cache.get_many(MODEL, 3, ["never embedded"]) == {}


# Vectors come back exactly as stored (64-bit floats), so cached runs repeat exactly.
def test_stored_vectors_come_back_exactly(tmp_path):
    cache = EmbeddingCache(tmp_path / "cache.sqlite3")
    vector = [0.1, -0.2, 1 / 3]

    cache.put_many(MODEL, 3, ["a text"], [vector])

    assert cache.get_many(MODEL, 3, ["a text", "another text"]) == {"a text": vector}


# The same text embedded by another model, or at another size, is a different vector.
def test_model_and_dimensions_are_part_of_the_key(tmp_path):
    cache = EmbeddingCache(tmp_path / "cache.sqlite3")
    cache.put_many(MODEL, 3, ["a text"], [[0.1, 0.2, 0.3]])

    assert cache.get_many("another-model", 3, ["a text"]) == {}
    assert cache.get_many(MODEL, 768, ["a text"]) == {}


# The cache lives on disk, so a new process (tomorrow's ingest) finds yesterday's vectors.
def test_vectors_survive_a_new_cache_object(tmp_path):
    EmbeddingCache(tmp_path / "cache.sqlite3").put_many(MODEL, 3, ["a text"], [[0.1, 0.2, 0.3]])

    found = EmbeddingCache(tmp_path / "cache.sqlite3").get_many(MODEL, 3, ["a text"])

    assert found == {"a text": [0.1, 0.2, 0.3]}


# Storing a text again (two processes racing, say) replaces it instead of failing.
def test_storing_a_text_twice_keeps_the_latest(tmp_path):
    cache = EmbeddingCache(tmp_path / "cache.sqlite3")
    cache.put_many(MODEL, 3, ["a text"], [[0.1, 0.2, 0.3]])

    cache.put_many(MODEL, 3, ["a text"], [[0.4, 0.5, 0.6]])

    assert cache.get_many(MODEL, 3, ["a text"]) == {"a text": [0.4, 0.5, 0.6]}


# Only hashes are stored, never the text itself (CLAUDE.md: never log document text).
def test_the_text_itself_is_not_stored(tmp_path):
    path = tmp_path / "cache.sqlite3"
    EmbeddingCache(path).put_many(MODEL, 3, ["secret clause 7"], [[0.1, 0.2, 0.3]])

    assert b"secret clause 7" not in path.read_bytes()
