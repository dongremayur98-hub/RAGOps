"""Figures (M6.3): pictures and charts drawn as vector graphics are found by PyMuPDF,
described by the vision model when RAGOPS_DESCRIBE_FIGURES is on, stored as figure assets
with their picture, and their descriptions become "figure" chunks. Optionally the pictures go
to the answer model with the question. Real storage, fake Gemini parts; no API calls.
"""

import copy
import importlib.util
import logging
from pathlib import Path

import pymupdf
import pytest

from ragops.auth.access import operator_access
from ragops.ingestion.assets import FIGURE_SYSTEM_INSTRUCTION, FigureDescription
from ragops.ingestion.chunking import figure_chunks
from ragops.ingestion.pdf_parser import find_figures
from ragops.ingestion.pipeline import IngestionError, settings_chunker_id
from ragops.models import RetrievedChunk
from ragops.providers.gemini import GenerationResult
from ragops.storage.vector_index import VectorIndex

OPERATOR = operator_access()

CHART_DESCRIPTION = "A bar chart of revenue by quarter: Q1 60, Q2 100, Q3 130, Q4 170 dollars."
CHART_CAPTION = "Figure 1. Revenue by quarter"
CHART_TEXT = CHART_CAPTION + "\n" + CHART_DESCRIPTION


class FakeVision:
    """Stands in for GeminiProvider.read_image_json: informative for the first picture it is
    shown, decoration for the others, unless told otherwise."""

    def __init__(self, informative=(True,)):
        self.informative = list(informative)
        self.calls = []

    def read_image_json(self, prompt, schema, image_png, *, system_instruction):
        self.calls.append({"prompt": prompt, "image": image_png, "system": system_instruction})
        informative = self.informative.pop(0) if self.informative else False
        return GenerationResult(
            value=FigureDescription(
                informative=informative, description=CHART_DESCRIPTION if informative else ""
            ),
            input_tokens=800,
            output_tokens=60,
            cost_usd=0.0002,
        )


def picture(red, green, blue):
    pixmap = pymupdf.Pixmap(pymupdf.csRGB, pymupdf.IRect(0, 0, 200, 120), False)
    pixmap.set_rect(pixmap.irect, (red, green, blue))
    return pixmap


# One page: a paragraph, a bar chart drawn with vector graphics and its caption, a framed box
# of text, and an embedded picture with its caption. Extra pages carry the same banner picture
# when banner_pages is set.
def make_figure_pdf(tmp_path, banner_pages=0, second_picture=True, filename="figures.pdf"):
    document = pymupdf.open()
    page = document.new_page()
    page.insert_text((72, 60), "Quarterly report. Revenue grew in every quarter of the year.")
    page.draw_line((90, 300), (90, 120))
    page.draw_line((90, 300), (400, 300))
    for number, height in enumerate([60, 100, 130, 170]):
        bar = pymupdf.Rect(110 + number * 70, 300 - height, 150 + number * 70, 300)
        page.draw_rect(bar, color=(0, 0, 1), fill=(0.2, 0.4, 0.8))
        page.insert_text((115 + number * 70, 315), f"Q{number + 1}", fontsize=9)
    page.insert_text((90, 335), CHART_CAPTION)
    box = pymupdf.Rect(72, 360, 540, 470)
    page.draw_rect(box)
    page.insert_textbox(box + (6, 6, -6, -6), "A plain note in a box, not a figure. " * 8)
    if second_picture:
        page.insert_image(pymupdf.Rect(72, 500, 312, 644), pixmap=picture(200, 120, 40))
        page.insert_text((72, 660), "Figure 2. The office building")
    for _ in range(banner_pages):
        extra = document.new_page()
        extra.insert_image(pymupdf.Rect(0, 0, 612, 120), pixmap=picture(10, 90, 10))
        extra.insert_text((72, 200), "Another page of text under the same banner picture.")
    path = tmp_path / filename
    document.save(path)
    document.close()
    return path


def with_figures(service, vision, **settings):
    service.settings = service.settings.model_copy(update={"describe_figures": True, **settings})
    service.read_image_json = None if vision is None else vision.read_image_json
    return service


def test_find_figures_finds_charts_and_pictures_but_not_text_boxes(tmp_path):
    chart, photo = find_figures(make_figure_pdf(tmp_path), 0.03)

    assert (chart.source, chart.caption) == ("drawing", CHART_CAPTION)
    assert chart.bbox == [66.0, 96.0, 424.0, 324.0]  # the bars' box plus room for the labels
    assert (photo.source, photo.caption) == ("image", "Figure 2. The office building")
    assert photo.bbox == [72.0, 500.0, 312.0, 644.0]


# A picture on more than 3 pages is a banner or logo; a small one is an icon.
def test_banners_and_small_pictures_are_not_figures(tmp_path):
    path = make_figure_pdf(tmp_path, banner_pages=4, second_picture=False)

    figures = find_figures(path, 0.03)

    assert [figure.source for figure in figures] == ["drawing"]
    assert find_figures(path, 0.5) == []  # nothing covers half a page


def test_figures_are_described_stored_and_chunked(fake_service, tmp_path):
    vision = FakeVision(informative=(True, False))
    service = with_figures(fake_service, vision)

    result = service.ingest(OPERATOR, make_figure_pdf(tmp_path), "report.pdf")

    record = result.record
    assert record.parser_version.endswith("+figures")
    assert record.chunker_id == "sentence-512-64-figures"
    assert "figures" in result.stage_seconds
    assert len(vision.calls) == 2
    assert vision.calls[0]["system"] == FIGURE_SYSTEM_INSTRUCTION
    assert CHART_CAPTION in vision.calls[0]["prompt"]
    chart, photo = service.assets.for_version(record.version_id)
    assert (chart.kind, chart.description, chart.has_image) == ("figure", CHART_TEXT, True)
    assert (photo.kind, photo.description, photo.has_image) == ("figure", None, True)
    stored = service.file_store.asset_path(record.version_id, chart.id).read_bytes()
    assert stored == vision.calls[0]["image"]

    [found, *_] = service.retrieve(OPERATOR, CHART_TEXT)[0]
    assert (found.text, found.kind, found.asset_id) == (CHART_TEXT, "figure", chart.id)
    assert found.chunk_id.startswith(f"{record.version_id}:1:")
    assert record.chunk_count == 2  # the page's text, and the chart; decoration makes none


# The same picture twice in a document costs one call; both places keep their asset.
def test_a_repeated_picture_is_described_once(fake_service, tmp_path):
    vision = FakeVision(informative=(True, True))
    document = pymupdf.open()
    for _ in range(2):
        page = document.new_page()
        page.insert_text((72, 60), "A page with the organization chart below it.")
        page.insert_image(pymupdf.Rect(72, 100, 312, 244), pixmap=picture(30, 60, 200))
    path = tmp_path / "twice.pdf"
    document.save(path)

    record = with_figures(fake_service, vision).ingest(OPERATOR, path, "twice.pdf").record

    assert len(vision.calls) == 1
    assets = fake_service.assets.for_version(record.version_id)
    assert [asset.page_number for asset in assets] == [1, 2]
    assert assets[0].sha256 == assets[1].sha256


def test_the_per_document_cap_leaves_the_rest_undescribed(fake_service, tmp_path, caplog):
    vision = FakeVision(informative=(True, True))
    service = with_figures(fake_service, vision, max_figures_per_document=1)

    with caplog.at_level(logging.WARNING, logger="ragops.ingestion.pipeline"):
        record = service.ingest(OPERATOR, make_figure_pdf(tmp_path), "report.pdf").record

    assert len(vision.calls) == 1
    assert len(service.assets.for_version(record.version_id)) == 1
    [warning] = [r for r in caplog.records if "undescribed" in r.getMessage()]
    assert warning.fields["figures_skipped"] == 1


def test_figures_without_a_vision_model_fail_loudly(fake_service, tmp_path):
    service = with_figures(fake_service, None)

    with pytest.raises(IngestionError, match="vision model"):
        service.ingest(OPERATOR, make_figure_pdf(tmp_path), "report.pdf")


def test_figures_are_off_by_default(fake_service, tmp_path):
    vision = FakeVision()
    fake_service.read_image_json = vision.read_image_json

    record = fake_service.ingest(OPERATOR, make_figure_pdf(tmp_path), "report.pdf").record

    assert vision.calls == []
    assert fake_service.assets.for_version(record.version_id) == []
    assert settings_chunker_id(fake_service.settings) == "sentence-512-64"


# With attach_figure_images, the chart's picture goes to the answer model with the question,
# and the prompt says which source it belongs to.
def test_figure_pictures_can_go_to_the_answer_model(fake_service, fake_llm, tmp_path):
    vision = FakeVision(informative=(True, False))
    # The question loses the chunk's line break, so the fake embedder's similarity drops;
    # answering at any similarity keeps the model call.
    service = with_figures(fake_service, vision, min_similarity_to_answer=0.0)
    record = service.ingest(OPERATOR, make_figure_pdf(tmp_path), "report.pdf").record
    chart = service.assets.for_version(record.version_id)[0]

    service.ask(OPERATOR, CHART_TEXT)
    assert fake_llm.images[-1] is None  # off by default

    service.settings = service.settings.model_copy(update={"attach_figure_images": True})
    service.ask(OPERATOR, CHART_TEXT)

    picture_bytes = service.file_store.asset_path(record.version_id, chart.id).read_bytes()
    assert fake_llm.images[-1] == [picture_bytes]
    assert "figures of sources S1" in fake_llm.prompts[-1]


# Only an asset of the chunk's own document is ever attached.
def test_an_asset_of_another_document_is_never_attached(fake_service, tmp_path):
    service = with_figures(fake_service, FakeVision())
    record = service.ingest(OPERATOR, make_figure_pdf(tmp_path), "report.pdf").record
    chart = service.assets.for_version(record.version_id)[0]

    def chunk_of(document_id):
        return RetrievedChunk(
            "c", document_id, "r.pdf", "R", 1, 0, "text", 0.9, kind="figure", asset_id=chart.id
        )

    assert service._figure_image(chunk_of(record.id)) is not None
    assert service._figure_image(chunk_of("another-document")) is None


def test_figure_chunks_split_long_descriptions_and_skip_decoration():
    class Figure:
        def __init__(self, figure_id, description):
            self.id, self.page_number, self.description = figure_id, 3, description

    sentences = [f"Bar {number} shows {number * 10} dollars." for number in range(80)]
    long_description = " ".join(sentences)
    figures = [Figure("decoration", None), Figure("chart", long_description)]

    chunks = figure_chunks("doc", "a.pdf", "A", figures, 64, 8, {3: 2})

    assert len(chunks) > 1
    assert {(chunk.kind, chunk.asset_id) for chunk in chunks} == {("figure", "chart")}
    assert [chunk.chunk_index for chunk in chunks] == list(range(2, 2 + len(chunks)))


SCRIPT_PATH = Path(__file__).parent.parent / "scripts" / "reindex.py"


def load_reindex():
    spec = importlib.util.spec_from_file_location("reindex", SCRIPT_PATH)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


# An experiment collection with figures: a dry run counts the vision calls and makes none; the
# real run describes and stores the figures once; another collection reuses them.
def test_reindex_describes_figures_once(fake_service, tmp_path):
    record = fake_service.ingest(OPERATOR, make_figure_pdf(tmp_path), "report.pdf").record
    vision = FakeVision(informative=(True, False))
    experiment = with_figures(copy.copy(fake_service), vision)
    experiment.vector_index = VectorIndex(tmp_path / "chroma", "chunks__test__768__figures")
    reindex = load_reindex()

    dry = reindex.reindex(experiment, dry_run=True)
    assert (dry["figure_calls"], len(vision.calls)) == (2, 0)

    totals = reindex.reindex(experiment)
    assert (totals["figure_calls"], totals["chunks"]) == (2, 2)
    assert len(fake_service.assets.for_version(record.version_id)) == 2

    again = copy.copy(experiment)
    again.vector_index = VectorIndex(tmp_path / "chroma", "chunks__test__768__figures-2")
    assert reindex.reindex(again)["figure_calls"] == 0
    assert len(vision.calls) == 2
