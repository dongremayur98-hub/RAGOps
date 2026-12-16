"""Tables (M6.2): PyMuPDF finds them, each becomes a table asset (Markdown, caption, picture),
and table chunks are made from it next to the page's text chunks when RAGOPS_EXTRACT_TABLES
is on. A long table is split between rows with the caption and header repeated. Real storage
and fake Gemini parts (the fake_service fixture); no API calls.
"""

import importlib.util
import logging
from pathlib import Path
from types import SimpleNamespace

import pytest
from llama_index.core.utils import get_tokenizer

from ragops.auth.access import operator_access
from ragops.ingestion.assets import table_markdown
from ragops.ingestion.chunking import table_chunks
from ragops.ingestion.pdf_parser import TABLE_FINDER_VERSION, find_tables, pick_caption
from ragops.ingestion.pipeline import settings_chunker_id
from ragops.storage.vector_index import VectorIndex, collection_name

OPERATOR = operator_access()

HEADER = ["Years of service", "Days of leave"]
ROWS = [["Less than 3", "13 days"], ["3 to 15", "20 days"], ["More than 15", "26 days"]]
CAPTION = "Table 1. Leave by years of service"
TABLE_MARKDOWN = (
    "| Years of service | Days of leave |\n"
    "| --- | --- |\n"
    "| Less than 3 | 13 days |\n"
    "| 3 to 15 | 20 days |\n"
    "| More than 15 | 26 days |"
)


def with_tables(service):
    service.settings = service.settings.model_copy(update={"extract_tables": True})
    return service


def test_find_tables_reads_header_rows_caption_and_position(make_table_pdf):
    [table] = find_tables(make_table_pdf(HEADER, ROWS))

    assert table.page_number == 1
    assert (table.header, table.rows, table.caption) == (HEADER, ROWS, CAPTION)
    assert table.bbox == [72.0, 150.0, 352.0, 238.0]


def test_a_page_without_ruled_tables_has_none(make_pdf):
    assert find_tables(make_pdf(["Just a paragraph of text.", "Another page."])) == []


@pytest.mark.parametrize(
    ("lines_above", "caption"),
    [
        (["Some paragraph ends here.", "Table 3-1. Annual Lease Value Table"], "Table 3-1."),
        (["Table 2. Rates", "(see the notes below)"], "Table 2. Rates"),  # nearest caption-like
        (["Payments of Pensions and Annuities"], "Payments of Pensions and Annuities"),
        (["which is the rate that applies to yours."], ""),  # the paragraph before the table
        ([], ""),
    ],
)
def test_pick_caption_prefers_caption_lines_and_skips_sentences(lines_above, caption):
    picked = pick_caption(lines_above)
    if caption:
        assert picked.startswith(caption)
    else:
        assert picked == ""


def test_table_markdown_escapes_pipes_in_cells():
    assert table_markdown(["a", "b|c"], [["1", ""]]) == "| a | b\\|c |\n| --- | --- |\n| 1 |  |"


def table_asset(markdown, caption="Table 9. Rates", page_number=2, asset_id="table-1"):
    return SimpleNamespace(
        kind="table",
        id=asset_id,
        page_number=page_number,
        extracted_markdown=markdown,
        description=caption,
    )


# Table chunks follow the page's text chunks, and a long table is split between rows with the
# caption and header at the top of every piece.
def test_a_long_table_is_split_with_caption_and_header_repeated():
    rows = [f"| Row {number} | {number * 100} dollars of allowance |" for number in range(60)]
    markdown = "\n".join(["| Item | Amount |", "| --- | --- |", *rows])

    chunks = table_chunks("doc", "a.pdf", "A", [table_asset(markdown)], 128, {2: 3})

    assert len(chunks) > 1
    assert [chunk.chunk_index for chunk in chunks] == list(range(3, 3 + len(chunks)))
    assert {(chunk.kind, chunk.asset_id, chunk.page_number) for chunk in chunks} == {
        ("table", "table-1", 2)
    }
    count_tokens = get_tokenizer()
    body_rows = []
    for chunk in chunks:
        lines = chunk.text.splitlines()
        assert lines[:3] == ["Table 9. Rates", "| Item | Amount |", "| --- | --- |"]
        assert len(count_tokens(chunk.text)) <= 128 + 8  # rows are counted one by one
        body_rows.extend(lines[3:])
    assert body_rows == rows  # every row once, in order
    assert chunks[0].id == "doc:2:3"


def test_a_table_without_body_rows_makes_no_chunk():
    header_only = "| Item | Amount |\n| --- | --- |"

    assert table_chunks("doc", "a.pdf", "A", [table_asset(header_only)], 512, {}) == []


def test_tables_become_assets_and_chunks_after_the_page_text(fake_service, make_table_pdf):
    service = with_tables(fake_service)

    result = service.ingest(OPERATOR, make_table_pdf(HEADER, ROWS), "leave.pdf")

    record = result.record
    assert record.status == "ready"
    assert record.parser_version.endswith("+tables")
    assert record.chunker_id == "sentence-512-64-tables"
    assert "tables" in result.stage_seconds
    [asset] = service.assets.for_version(record.version_id)
    assert (asset.kind, asset.page_number, asset.has_image) == ("table", 1, True)
    assert asset.extracted_markdown == TABLE_MARKDOWN
    assert asset.description == CAPTION
    assert asset.produced_by == TABLE_FINDER_VERSION
    image = service.file_store.asset_path(record.version_id, asset.id).read_bytes()
    assert image.startswith(b"\x89PNG")

    table_text = CAPTION + "\n" + TABLE_MARKDOWN
    [found, *_] = service.retrieve(OPERATOR, table_text)[0]
    assert (found.text, found.kind, found.asset_id) == (table_text, "table", asset.id)
    assert found.chunk_id == f"{record.version_id}:1:1"  # after the page's text chunk


def test_tables_are_off_by_default(fake_service, make_table_pdf):
    record = fake_service.ingest(OPERATOR, make_table_pdf(HEADER, ROWS), "leave.pdf").record

    assert fake_service.assets.for_version(record.version_id) == []
    assert "+tables" not in record.parser_version
    assert settings_chunker_id(fake_service.settings) == "sentence-512-64"


# Table chunks change the set of chunks, so they get their own collection name.
def test_the_collection_name_says_tables(fake_service):
    settings = fake_service.settings
    plain = collection_name("m", 768, settings_chunker_id(settings))
    tables = collection_name("m", 768, settings_chunker_id(with_tables(fake_service).settings))

    assert (plain, tables) == ("chunks__m__768__sentence-512-64", plain + "-tables")


SCRIPT_PATH = Path(__file__).parent.parent / "scripts" / "reindex.py"


def load_reindex():
    spec = importlib.util.spec_from_file_location("reindex", SCRIPT_PATH)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


# An experiment collection with tables: the tables are found once, stored as the version's
# table assets, and become chunks; the default collection and the registry are unchanged.
def test_reindex_adds_tables_to_an_experiment_collection(fake_service, make_table_pdf, tmp_path):
    import copy

    record = fake_service.ingest(OPERATOR, make_table_pdf(HEADER, ROWS), "leave.pdf").record
    experiment = with_tables(copy.copy(fake_service))
    experiment.vector_index = VectorIndex(tmp_path / "chroma", "chunks__test__768__tables")
    reindex = load_reindex()

    dry = reindex.reindex(experiment, dry_run=True)
    assert dry["chunks"] == 2
    assert fake_service.assets.for_version(record.version_id) == []  # a dry run stores nothing

    totals = reindex.reindex(experiment)

    assert totals["chunks"] == 2
    [asset] = fake_service.assets.for_version(record.version_id)
    assert asset.kind == "table"
    [found, *_] = experiment.retrieve(OPERATOR, CAPTION + "\n" + TABLE_MARKDOWN)[0]
    assert (found.kind, found.asset_id) == ("table", asset.id)
    assert fake_service.registry.get(record.id).chunker_id == "sentence-512-64"


class CrashingChild:
    """Stands in for the table child process: dies on the pages in crash_on (each time it is
    started there with the layout model, or always for pages in always_crash)."""

    def __init__(self, crash_on, always_crash=()):
        self.crash_on = set(crash_on)
        self.always_crash = set(always_crash)
        self.runs = []

    def __call__(self, path, start_page, without_layout):
        self.runs.append((start_page, sorted(without_layout)))
        assert len(self.runs) <= 10, "find_tables keeps restarting the child"
        tables = []
        for page_number in range(start_page, 6):
            layout = page_number not in without_layout
            if page_number in self.always_crash or (page_number in self.crash_on and layout):
                return tables, page_number
            tables.append(SimpleNamespace(page_number=page_number))
        return tables, None


# A page that crashes the layout model is read again without it, and the rest after it.
def test_a_crash_rereads_the_page_without_the_layout_model(caplog):
    child = CrashingChild(crash_on={3})

    with caplog.at_level(logging.WARNING, logger="ragops.ingestion.pdf_parser"):
        tables = find_tables(Path("any.pdf"), run_child=child)

    assert [table.page_number for table in tables] == [1, 2, 3, 4, 5]
    assert child.runs == [(1, []), (3, [3])]
    assert [r.fields["page"] for r in caplog.records if "crashed" in r.getMessage()] == [3]


# A page that crashes even without the layout model is skipped; nothing else is lost.
def test_a_page_that_always_crashes_is_skipped():
    child = CrashingChild(crash_on=set(), always_crash={2})

    tables = find_tables(Path("any.pdf"), run_child=child)

    assert [table.page_number for table in tables] == [1, 3, 4, 5]
    assert child.runs == [(1, []), (2, [2]), (3, [2])]


# The child is a real process: a file it cannot open stops detection with a clear error.
def test_the_child_reports_a_failure_before_any_page(tmp_path):
    not_a_pdf = tmp_path / "broken.pdf"
    not_a_pdf.write_bytes(b"not a pdf at all")

    with pytest.raises(RuntimeError, match="table detection stopped"):
        find_tables(not_a_pdf)
