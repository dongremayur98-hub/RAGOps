"""Makes scanned copies of corpus PDFs and the golden subset that evaluates them (M6.1).

    uv run python -I scripts/make_scanned_subset.py
    uv run python -I scripts/make_scanned_subset.py --files hr/dol-fmla-employee-guide.pdf

The corpus PDFs all have a text layer, so scanned documents are made from them: each page a
golden item cites is replaced by a picture of itself (no text layer, as a scanner makes it),
and every other page is copied unchanged (--all-pages pictures every page). The copies keep
their file names under --output-dir, so golden evidence ("hr/leave.pdf", page, quote) matches
them as it matches the originals, and each picture page costs one vision call when ingested.

The subset (eval/datasets/golden_scanned_v1.jsonl) holds the answerable golden items with
evidence in a scanned file, unchanged. Compare, on that subset:
- the originals, as indexed now (the text-layer upper bound);
- the copies ingested into another data folder with RAGOPS_OCR_SCANNED_PAGES=true.
Copy data/embedding_cache.sqlite3 into that folder first: the unchanged pages are then
embedded from the cache, and only the transcribed pages cost new embeddings.
"""

import argparse
import sys
from collections import Counter
from pathlib import Path

from ragops.evaluation.golden import GoldenItem, load_golden_items, write_golden_items
from ragops.ingestion.pdf_parser import write_scanned_copy

DEFAULT_DATASET = Path("eval/datasets/golden_v1.jsonl")
DEFAULT_SUBSET = Path("eval/datasets/golden_scanned_v1.jsonl")
DEFAULT_CORPUS_DIR = Path.home() / "RAGOps-corpus"
DEFAULT_OUTPUT_DIR = Path.home() / "RAGOps-corpus-scanned"
DEFAULT_FILE_COUNT = 2  # the blueprint asks for at least 2 scanned documents


# The files cited by the most answerable items (ties by name), when none are given.
def most_cited_files(items: list[GoldenItem], count: int) -> list[str]:
    citing_items = Counter()
    for item in items:
        for file in {evidence.file for evidence in item.evidence}:
            citing_items[file] += 1
    ranked = sorted(citing_items.items(), key=lambda pair: (-pair[1], pair[0]))
    return [file for file, _ in ranked[:count]]


# The 1-based pages of this file that golden items cite.
def cited_pages(items: list[GoldenItem], file: str) -> set[int]:
    pages = set()
    for item in items:
        for evidence in item.evidence:
            if evidence.file == file:
                pages.add(evidence.page)
    return pages


# The answerable items with evidence in one of these files.
def scanned_subset(items: list[GoldenItem], files: list[str]) -> list[GoldenItem]:
    chosen = set(files)
    subset = []
    for item in items:
        if item.answerable and any(evidence.file in chosen for evidence in item.evidence):
            subset.append(item)
    return subset


def main() -> int:
    parser = argparse.ArgumentParser(description="Make scanned corpus copies and their subset.")
    parser.add_argument("--dataset", type=Path, default=DEFAULT_DATASET)
    parser.add_argument("--subset", type=Path, default=DEFAULT_SUBSET, help="subset to write")
    parser.add_argument("--corpus-dir", type=Path, default=DEFAULT_CORPUS_DIR)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument("--files", nargs="*", help="evidence paths, like hr/leave.pdf")
    parser.add_argument("--all-pages", action="store_true", help="picture every page")
    parser.add_argument("--dpi", type=int, default=150)
    arguments = parser.parse_args()

    items = load_golden_items(arguments.dataset)
    files = arguments.files or most_cited_files(items, DEFAULT_FILE_COUNT)
    total_pictured = 0
    for file in files:
        source = arguments.corpus_dir / file
        if not source.is_file():
            print(f"{source} not found; run scripts/fetch_corpus.py first")
            return 1
        pages = None if arguments.all_pages else cited_pages(items, file)
        pictured = write_scanned_copy(source, arguments.output_dir / file, pages, arguments.dpi)
        total_pictured += pictured
        print(f"{file}: {pictured} pages pictured")
    subset = scanned_subset(items, files)
    write_golden_items(arguments.subset, subset)
    print(f"{len(subset)} items written to {arguments.subset}")
    print(f"ingesting the copies with OCR on needs about {total_pictured} vision calls")
    return 0


if __name__ == "__main__":
    sys.exit(main())
