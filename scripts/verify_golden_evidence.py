"""Checks that every evidence quote in a golden dataset really appears on the page it names.

Run from the repo root (needs the corpus, see scripts/fetch_corpus.py):
    uv run python scripts/verify_golden_evidence.py
    uv run python scripts/verify_golden_evidence.py --dataset eval/datasets/golden_v0.jsonl

Text is compared after the same normalization on both sides, so line breaks, hyphenation,
curly quotes, dot leaders in tables and letter case don't cause false failures.
Exits with status 1 if any quote is not found.
"""

import argparse
import re
import sys
import unicodedata
from pathlib import Path

from ragops.evaluation.corpus import load_manifest
from ragops.evaluation.golden import load_golden_items
from ragops.ingestion.cleaning import clean_text
from ragops.ingestion.pdf_parser import parse_pdf

DEFAULT_DATASET = Path("eval/datasets/golden_v0.jsonl")
DEFAULT_MANIFEST = Path("eval/corpus_manifest.csv")
DEFAULT_CORPUS_DIR = Path.home() / "RAGOps-corpus"
CHARACTER_REPLACEMENTS = {"’": "'", "‘": "'", "“": '"', "”": '"', "–": "-", "—": "-"}


# Turns text into a comparable form: same characters, no hyphenation or dot leaders, one case.
def normalize(text: str) -> str:
    text = unicodedata.normalize("NFKC", text)
    for original, replacement in CHARACTER_REPLACEMENTS.items():
        text = text.replace(original, replacement)
    text = re.sub(r"(?:\s*\.){3,}", " ", text)  # dot leaders such as "1,000 to 1,999 . . . 850"
    text = re.sub(r"-\s+", "", text)  # words split across lines: "com-\nmuter" -> "commuter"
    text = text.replace("-", "")  # so "self-employed" matches however it was split
    return " ".join(text.split()).lower()


# Checks every evidence entry of every item and prints one line per problem.
def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--dataset", type=Path, default=DEFAULT_DATASET)
    parser.add_argument("--manifest", type=Path, default=DEFAULT_MANIFEST)
    parser.add_argument("--corpus-dir", type=Path, default=DEFAULT_CORPUS_DIR)
    arguments = parser.parse_args()

    items = load_golden_items(arguments.dataset)
    known_files = set()
    for entry in load_manifest(arguments.manifest):
        known_files.add(entry.file)

    parsed_files = {}  # each PDF is parsed once, however many quotes cite it
    checked = 0
    problems = 0
    for item in items:
        for evidence in item.evidence:
            checked += 1
            if evidence.file not in known_files:
                print(f"  {item.id}: {evidence.file} is not in the manifest")
                problems += 1
                continue
            if evidence.file not in parsed_files:
                parsed_files[evidence.file] = parse_pdf(arguments.corpus_dir / evidence.file)
            pages = parsed_files[evidence.file].pages
            if evidence.page > len(pages):
                print(f"  {item.id}: {evidence.file} has only {len(pages)} pages")
                problems += 1
                continue
            # Checked against cleaned text, which is what chunks will contain.
            page_text = normalize(clean_text(pages[evidence.page - 1].text))
            if normalize(evidence.quote) not in page_text:
                print(f"  {item.id}: quote not found on {evidence.file} page {evidence.page}")
                problems += 1

    print(f"\n{len(items)} items, {checked} evidence quotes checked, {problems} problem(s)")
    return 0 if problems == 0 else 1


if __name__ == "__main__":
    sys.exit(main())
