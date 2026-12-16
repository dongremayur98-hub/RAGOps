"""Scanned pages (M6.1): a page without a text layer is rendered and read by the vision model
when RAGOPS_OCR_SCANNED_PAGES is on. Its chunks are marked "ocr" and point at the page image,
which is stored as an asset; citations keep the asset id. Real storage and a fake vision model
(the fake_service fixture); no API calls.
"""

import logging

import pymupdf
import pytest

from ragops.auth.access import operator_access
from ragops.ingestion.assets import (
    OCR_SYSTEM_INSTRUCTION,
    PageTranscription,
    label_ocr_chunks,
    pages_with_stored_transcriptions,
)
from ragops.ingestion.pipeline import IngestionError
from ragops.models import AssetRecord, Chunk, PageText
from ragops.providers.gemini import GenerationResult

OPERATOR = operator_access()

SCANNED_TEXT = "Employees accrue two days of annual leave every month."
TYPED_TEXT = "The office opens at nine in the morning on weekdays."
PNG_SIGNATURE = b"\x89PNG\r\n\x1a\n"


class FakeVision:
    """Stands in for GeminiProvider.read_image_json: returns the next preset transcription."""

    def __init__(self, texts, legible=True):
        self.texts = list(texts)
        self.legible = legible
        self.calls = []

    def read_image_json(self, prompt, schema, image_png, *, system_instruction):
        self.calls.append(
            {"prompt": prompt, "schema": schema, "image": image_png, "system": system_instruction}
        )
        text = self.texts.pop(0) if self.legible else ""
        return GenerationResult(
            value=PageTranscription(legible=self.legible, text=text),
            input_tokens=1000,
            output_tokens=50,
            cost_usd=0.0002,
        )


# A PDF whose pages are images of text, as a scanner makes them: no text layer at all.
# A page given as ("typed", text) gets an ordinary text layer instead.
def make_scanned_pdf(tmp_path, pages, filename="scan.pdf"):
    source = pymupdf.open()
    scanned = pymupdf.open()
    for page_spec in pages:
        typed = isinstance(page_spec, tuple)
        text = page_spec[1] if typed else page_spec
        new_page = scanned.new_page()
        if typed:
            new_page.insert_text((72, 72), text)
            continue
        source_page = source.new_page()
        source_page.insert_text((72, 72), text)
        new_page.insert_image(new_page.rect, pixmap=source_page.get_pixmap(dpi=72))
    path = tmp_path / filename
    scanned.save(path)
    return path


# The fake service with OCR switched on (and other settings changed) and this vision model.
def with_ocr(service, vision, **settings):
    service.settings = service.settings.model_copy(update={"ocr_scanned_pages": True, **settings})
    service.read_image_json = None if vision is None else vision.read_image_json
    return service


def test_a_scanned_page_is_transcribed_and_its_chunks_are_marked_ocr(fake_service, tmp_path):
    vision = FakeVision([SCANNED_TEXT])
    service = with_ocr(fake_service, vision)

    result = service.ingest(OPERATOR, make_scanned_pdf(tmp_path, [SCANNED_TEXT]), "scan.pdf")

    record = result.record
    assert record.status == "ready"
    assert record.parser_version.endswith("+ocr")
    assert result.empty_pages == 0
    assert "ocr" in result.stage_seconds
    [call] = vision.calls
    assert call["image"].startswith(PNG_SIGNATURE)
    assert call["schema"] is PageTranscription
    assert call["system"] == OCR_SYSTEM_INSTRUCTION

    [asset] = service.assets.for_version(record.version_id)
    assert (asset.kind, asset.page_number, asset.has_image) == ("page_image", 1, True)
    assert asset.extracted_markdown == SCANNED_TEXT
    assert asset.produced_by == service.settings.vision_model
    image_path = service.file_store.asset_path(record.version_id, asset.id)
    assert image_path.read_bytes() == call["image"]

    [found, *_] = service.retrieve(OPERATOR, SCANNED_TEXT)[0]
    assert (found.text, found.kind, found.asset_id) == (SCANNED_TEXT, "ocr", asset.id)


# A citation of an OCR chunk keeps its page image's id, stored with the conversation.
def test_a_citation_of_a_scanned_page_carries_its_asset(fake_service, tmp_path):
    service = with_ocr(fake_service, FakeVision([SCANNED_TEXT]))
    record = service.ingest(OPERATOR, make_scanned_pdf(tmp_path, [SCANNED_TEXT]), "s.pdf").record
    [asset] = service.assets.for_version(record.version_id)

    conversation, answer, _ = service.chat(OPERATOR, SCANNED_TEXT)

    assert answer.citations[0].asset_id == asset.id
    _, messages = service.conversation_detail(OPERATOR, conversation.id)
    assert messages[-1].citations[0].asset_id == asset.id


# Pages that have a text layer are never sent to the model, and stay "text".
def test_only_pages_without_text_are_sent_to_the_vision_model(fake_service, tmp_path):
    vision = FakeVision([SCANNED_TEXT])
    service = with_ocr(fake_service, vision)
    path = make_scanned_pdf(tmp_path, [("typed", TYPED_TEXT), SCANNED_TEXT])

    record = service.ingest(OPERATOR, path, "mixed.pdf").record

    assert len(vision.calls) == 1
    assert vision.calls[0]["prompt"] == "Transcribe page 2 of this document."
    assert [asset.page_number for asset in service.assets.for_version(record.version_id)] == [2]
    [typed, *_] = service.retrieve(OPERATOR, TYPED_TEXT)[0]
    assert (typed.page_number, typed.kind, typed.asset_id) == (1, "text", None)
    [scanned, *_] = service.retrieve(OPERATOR, SCANNED_TEXT)[0]
    assert (scanned.page_number, scanned.kind) == (2, "ocr")


# The per-document cap bounds what one long scan can spend; the pages left out are logged.
def test_the_per_document_cap_leaves_the_rest_unread_and_says_so(fake_service, tmp_path, caplog):
    vision = FakeVision([SCANNED_TEXT, "never read"])
    service = with_ocr(fake_service, vision, max_ocr_pages_per_document=1)
    path = make_scanned_pdf(tmp_path, [SCANNED_TEXT, "Second scanned page."])

    with caplog.at_level(logging.WARNING, logger="ragops.ingestion.pipeline"):
        result = service.ingest(OPERATOR, path, "long.pdf")

    assert len(vision.calls) == 1
    assert result.empty_pages == 1
    assert len(service.assets.for_version(result.record.version_id)) == 1
    [warning] = [r for r in caplog.records if "left unread" in r.getMessage()]
    assert warning.fields["ocr_pages_skipped"] == 1


# An illegible page keeps its image (someone can look at it) but makes no chunks.
def test_an_illegible_page_keeps_its_image_without_text(fake_service, tmp_path):
    service = with_ocr(fake_service, FakeVision([], legible=False))
    path = make_scanned_pdf(tmp_path, [("typed", TYPED_TEXT), "smudged"])

    result = service.ingest(OPERATOR, path, "smudged.pdf")

    [asset] = service.assets.for_version(result.record.version_id)
    assert (asset.has_image, asset.extracted_markdown) == (True, None)
    assert result.empty_pages == 1
    assert result.record.chunk_count == 1


def test_ocr_without_a_vision_model_fails_loudly(fake_service, tmp_path):
    service = with_ocr(fake_service, None)

    with pytest.raises(IngestionError, match="vision model"):
        service.ingest(OPERATOR, make_scanned_pdf(tmp_path, [SCANNED_TEXT]), "scan.pdf")

    [document] = service.registry.list_documents(OPERATOR)
    assert document.status == "failed"


# OCR is off by default (until an evaluation shows it helps): a scan fails as before, with a
# hint, and the model is never called.
def test_ocr_is_off_by_default(fake_service, tmp_path):
    vision = FakeVision([SCANNED_TEXT])
    fake_service.read_image_json = vision.read_image_json

    with pytest.raises(IngestionError, match="RAGOPS_OCR_SCANNED_PAGES"):
        fake_service.ingest(OPERATOR, make_scanned_pdf(tmp_path, [SCANNED_TEXT]), "scan.pdf")

    assert vision.calls == []


# A failure after the transcription removes the version's assets and their images.
def test_a_failed_ingestion_removes_its_assets(fake_service, tmp_path):
    service = with_ocr(fake_service, FakeVision([SCANNED_TEXT]))

    def failing_embedder(chunks):
        raise RuntimeError("embedding service down")

    service.embed_documents = failing_embedder

    with pytest.raises(RuntimeError, match="embedding service down"):
        service.ingest(OPERATOR, make_scanned_pdf(tmp_path, [SCANNED_TEXT]), "scan.pdf")

    [document] = service.registry.list_documents(OPERATOR)
    assert document.status == "failed"
    assert service.assets.for_version(document.version_id) == []
    assets_folder = service.file_store.path_for(document.version_id).parent / "assets"
    assert not assets_folder.exists()


# Deleting the document removes its asset rows (they go with the version) and images.
def test_the_purge_removes_assets_and_their_images(fake_service, tmp_path):
    service = with_ocr(fake_service, FakeVision([SCANNED_TEXT]))
    record = service.ingest(OPERATOR, make_scanned_pdf(tmp_path, [SCANNED_TEXT]), "s.pdf").record
    [asset] = service.assets.for_version(record.version_id)
    image_path = service.file_store.asset_path(record.version_id, asset.id)

    service.request_delete(OPERATOR, record.id)
    service.run_next_job("worker-test")

    assert service.assets.get(asset.id) is None
    assert not image_path.exists()


def make_asset(page_number, kind="page_image", text="Stored transcription."):
    return AssetRecord(
        id=f"asset-{page_number}",
        tenant_id="t",
        document_id="d",
        document_version_id="v",
        kind=kind,
        page_number=page_number,
        bbox=None,
        has_image=True,
        extracted_markdown=text,
        description=None,
        sha256=None,
        produced_by="vision-model",
        created_at="2026-12-16T00:00:00+00:00",
    )


# Re-chunking puts stored transcriptions back into the scanned pages, without the model.
def test_stored_transcriptions_refill_only_scanned_pages():
    pages = [
        PageText(1, "Typed page text.", needs_ocr=False),
        PageText(2, "", needs_ocr=True),
        PageText(3, "", needs_ocr=True),
    ]
    assets = [make_asset(1, kind="table"), make_asset(2), make_asset(3, text=None)]

    refilled = pages_with_stored_transcriptions(pages, assets)

    assert [page.text for page in refilled] == ["Typed page text.", "Stored transcription.", ""]


def test_only_chunks_of_transcribed_pages_are_labeled_ocr():
    chunks = [
        Chunk("v:1:0", "d", "a.pdf", "A", 1, 0, "Typed."),
        Chunk("v:2:0", "d", "a.pdf", "A", 2, 0, "Scanned."),
        Chunk("v:2:1", "d", "a.pdf", "A", 2, 1, "| a |", kind="table", asset_id="table-1"),
    ]

    labeled = label_ocr_chunks(chunks, {2: "page-2"})

    assert [(chunk.kind, chunk.asset_id) for chunk in labeled] == [
        ("text", None),
        ("ocr", "page-2"),
        ("table", "table-1"),
    ]
