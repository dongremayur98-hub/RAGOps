"""Tests for scripts/reindex.py: building an experiment collection from stored originals."""

import copy
import importlib.util
from pathlib import Path

from ragops.auth.access import operator_access
from ragops.providers.gemini import DailyQuotaExceededError
from ragops.storage.embedding_cache import EmbeddingCache
from ragops.storage.vector_index import VectorIndex

OPERATOR = operator_access()

SCRIPT_PATH = Path(__file__).parent.parent / "scripts" / "reindex.py"
SENTENCE = "Employees accrue annual leave every month of the year.\n"


def load_script():
    spec = importlib.util.spec_from_file_location("reindex", SCRIPT_PATH)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


# A second service over the same registry and files, on the 256-token collection.
def experiment_service(fake_service, tmp_path):
    service = copy.copy(fake_service)
    service.settings = fake_service.settings.model_copy(
        update={"chunk_size_tokens": 128, "chunk_overlap_tokens": 16}
    )
    service.vector_index = VectorIndex(tmp_path / "chroma", "chunks__test__768__sentence-128-16")
    return service


def test_reindex_builds_the_experiment_collection_without_touching_the_default(
    fake_service, make_pdf, tmp_path
):
    ingested = fake_service.ingest(OPERATOR, make_pdf([SENTENCE * 40]), "leave.pdf")
    default_count = fake_service.vector_index.count()
    experiment = experiment_service(fake_service, tmp_path)

    totals = load_script().reindex(experiment)

    assert totals["documents"] == 1
    assert experiment.vector_index.count(ingested.record.id) == totals["chunks"]
    assert totals["chunks"] > default_count  # smaller chunks, more of them
    assert fake_service.vector_index.count() == default_count
    assert fake_service.registry.get(ingested.record.id).chunker_id == "sentence-512-64"


def test_reindex_skips_documents_already_in_the_collection(fake_service, make_pdf, tmp_path):
    fake_service.ingest(OPERATOR, make_pdf([SENTENCE * 40]), "leave.pdf")
    experiment = experiment_service(fake_service, tmp_path)
    script = load_script()
    script.reindex(experiment)

    again = script.reindex(experiment)

    assert again["already_indexed"] == 1
    assert again["chunks"] == 0


def test_dry_run_counts_uncached_texts_and_indexes_nothing(fake_service, make_pdf, tmp_path):
    fake_service.ingest(OPERATOR, make_pdf([SENTENCE * 40]), "leave.pdf")
    experiment = experiment_service(fake_service, tmp_path)
    cache = EmbeddingCache(tmp_path / "embedding_cache.sqlite3")

    totals = load_script().reindex(experiment, cache, dry_run=True)

    assert 0 < totals["uncached_texts"] <= totals["chunks"]  # repeated texts count once
    assert experiment.vector_index.count() == 0


def test_the_daily_quota_stops_the_run_cleanly(fake_service, fake_embedder, make_pdf, tmp_path):
    fake_service.ingest(OPERATOR, make_pdf([SENTENCE * 40]), "leave.pdf")
    experiment = experiment_service(fake_service, tmp_path)
    fake_embedder.error_to_raise = DailyQuotaExceededError("quota")

    totals = load_script().reindex(experiment)

    assert "DailyQuotaExceededError" in totals["stopped_by"]
    assert experiment.vector_index.count() == 0


# A scanned page is re-chunked from its stored transcription, without the vision model.
def test_reindex_reuses_stored_transcriptions(fake_service, tmp_path):
    from test_ocr_ingestion import SCANNED_TEXT, FakeVision, make_scanned_pdf, with_ocr

    with_ocr(fake_service, FakeVision([SCANNED_TEXT]))
    record = fake_service.ingest(
        OPERATOR, make_scanned_pdf(tmp_path, [SCANNED_TEXT]), "scan.pdf"
    ).record
    [asset] = fake_service.assets.for_version(record.version_id)
    experiment = experiment_service(fake_service, tmp_path)
    experiment.read_image_json = None  # a call would fail

    totals = load_script().reindex(experiment)

    assert totals["chunks"] == 1
    [chunk, *_] = experiment.retrieve(OPERATOR, SCANNED_TEXT)[0]
    assert (chunk.text, chunk.kind, chunk.asset_id) == (SCANNED_TEXT, "ocr", asset.id)
