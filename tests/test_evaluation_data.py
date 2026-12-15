"""Tests for the corpus manifest and golden dataset: the loaders and the committed files."""

import json
from pathlib import Path

import pytest
from pydantic import ValidationError

from ragops.evaluation.corpus import CorpusEntry, file_sha256, load_manifest
from ragops.evaluation.golden import GoldenItem, load_golden_items

REPO_ROOT = Path(__file__).parent.parent
MANIFEST_PATH = REPO_ROOT / "eval" / "corpus_manifest.csv"
GOLDEN_V0_PATH = REPO_ROOT / "eval" / "datasets" / "golden_v0.jsonl"
VALID_SHA256 = "a" * 64


# Builds a valid manifest row; tests override one field at a time to break it.
def make_corpus_entry(**overrides):
    values = {
        "file": "hr/guide.pdf",
        "department": "hr",
        "title": "A guide",
        "publisher": "U.S. Department of Labor",
        "url": "https://www.dol.gov/guide.pdf",
        "license": "Public domain (U.S. government work)",
        "sha256": VALID_SHA256,
        "pages": 10,
        "tags": ["text"],
    }
    values.update(overrides)
    return CorpusEntry(**values)


# Builds a valid answerable golden item; tests override fields to break it.
def make_golden_item(**overrides):
    values = {
        "id": "hr-001",
        "question": "How many weeks of leave?",
        "answerable": True,
        "reference_answer": "12 workweeks.",
        "evidence": [{"file": "hr/guide.pdf", "page": 3, "quote": "12 workweeks of leave"}],
        "department": "hr",
        "type": "factoid",
        "difficulty": "easy",
        "source": "synthetic",
        "reviewed": False,
    }
    values.update(overrides)
    return GoldenItem(**values)


# --- Corpus manifest rows --------------------------------------------------------------


def test_valid_corpus_entry_loads():
    entry = make_corpus_entry()
    assert entry.department == "hr"


@pytest.mark.parametrize(
    ("field_name", "bad_value"),
    [
        ("sha256", "not-a-hash"),
        ("url", "http://www.dol.gov/guide.pdf"),  # downloads must be HTTPS
        ("file", "legal/guide.pdf"),  # file must sit in its department's folder
        ("department", "marketing"),
        ("pages", 0),
    ],
)
def test_invalid_corpus_entry_fails(field_name, bad_value):
    with pytest.raises(ValidationError):
        make_corpus_entry(**{field_name: bad_value})


# The fingerprint must match the standard SHA-256 of the file's bytes.
def test_file_sha256_matches_known_value(tmp_path):
    sample_file = tmp_path / "sample.bin"
    sample_file.write_bytes(b"abc")
    expected = "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad"
    assert file_sha256(sample_file) == expected


# Tags are stored in the CSV as one semicolon-separated column.
def test_load_manifest_splits_tags_and_rejects_duplicate_files(tmp_path):
    header = "file,department,title,publisher,url,license,sha256,pages,tags,notes\n"
    row = f"hr/a.pdf,hr,A,DOL,https://x.gov/a.pdf,Public domain,{VALID_SHA256},3,text;tables,\n"
    manifest_file = tmp_path / "manifest.csv"

    manifest_file.write_text(header + row)
    assert load_manifest(manifest_file)[0].tags == ["text", "tables"]

    manifest_file.write_text(header + row + row)
    with pytest.raises(ValueError, match="more than once"):
        load_manifest(manifest_file)


# --- Golden items ----------------------------------------------------------------------


def test_valid_golden_item_loads():
    item = make_golden_item()
    assert item.evidence[0].page == 3


# An answerable question without evidence can't be scored for retrieval.
def test_answerable_item_without_evidence_fails():
    with pytest.raises(ValidationError):
        make_golden_item(evidence=[])


# Unanswerable items must have no evidence and must be typed "unanswerable".
def test_unanswerable_item_rules():
    valid = make_golden_item(
        answerable=False, type="unanswerable", reference_answer="", evidence=[]
    )
    assert valid.answerable is False

    with pytest.raises(ValidationError):
        make_golden_item(answerable=False, type="unanswerable", reference_answer="")
    with pytest.raises(ValidationError):
        make_golden_item(answerable=False, type="factoid", reference_answer="", evidence=[])


# "multi-page" needs evidence on at least two pages; "multi-document" in at least two files.
def test_multi_page_and_multi_document_need_enough_evidence():
    with pytest.raises(ValidationError):
        make_golden_item(type="multi-page")
    with pytest.raises(ValidationError):
        make_golden_item(type="multi-document")

    two_pages = [
        {"file": "hr/guide.pdf", "page": 3, "quote": "first part"},
        {"file": "hr/guide.pdf", "page": 4, "quote": "second part"},
    ]
    assert make_golden_item(type="multi-page", evidence=two_pages).type == "multi-page"


# Duplicate ids would make per-question results ambiguous.
def test_load_golden_items_rejects_duplicate_ids(tmp_path):
    item_json = make_golden_item().model_dump_json()
    golden_file = tmp_path / "golden.jsonl"
    golden_file.write_text(item_json + "\n" + item_json + "\n")

    with pytest.raises(ValueError, match="hr-001"):
        load_golden_items(golden_file)


# A broken line must name its line number, so it's easy to find in a long file.
def test_load_golden_items_reports_the_bad_line(tmp_path):
    golden_file = tmp_path / "golden.jsonl"
    golden_file.write_text(make_golden_item().model_dump_json() + "\n" + json.dumps({"id": 1}))

    with pytest.raises(ValueError, match="line 2"):
        load_golden_items(golden_file)


# --- The committed data files (M0.4 acceptance criteria) --------------------------------


def test_committed_manifest_meets_the_corpus_plan():
    entries = load_manifest(MANIFEST_PATH)

    departments = set()
    scanned_count = 0
    for entry in entries:
        departments.add(entry.department)
        if "scanned" in entry.tags:
            scanned_count += 1

    assert 15 <= len(entries) <= 25
    assert departments == {"hr", "legal", "finance"}
    assert scanned_count >= 2


def test_committed_golden_v0_meets_the_plan():
    items = load_golden_items(GOLDEN_V0_PATH)
    pages_by_file = {}
    for entry in load_manifest(MANIFEST_PATH):
        pages_by_file[entry.file] = entry.pages

    type_counts = {}
    for item in items:
        type_counts[item.type] = type_counts.get(item.type, 0) + 1
        for evidence in item.evidence:
            assert evidence.file in pages_by_file, f"{item.id}: {evidence.file} not in manifest"
            assert evidence.page <= pages_by_file[evidence.file], f"{item.id}: page out of range"

    assert len(items) >= 15
    assert type_counts.get("unanswerable", 0) >= 3
    assert type_counts.get("unanswerable", 0) / len(items) >= 0.15
    assert type_counts.get("table", 0) >= 3
    assert type_counts.get("multi-page", 0) >= 2
