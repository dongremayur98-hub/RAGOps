"""Drafts golden-set candidate questions from indexed corpus chunks, for a person to review.

Run from the repo root, after the corpus is ingested:
    uv run python scripts/draft_candidates.py

For a fixed sample of chunks from each ready corpus document, the generation model drafts one
question, answer and supporting quote. A draft whose quote isn't in its chunk is kept as
"dropped", so it isn't drafted again. Review the "pending" ones with app/review_app.py.

Each draft is one generation call (no embeddings). The file is written as it goes: the script
stops at a daily limit, and running it again carries on where it stopped.
"""

import argparse
import sys
from pathlib import Path

from ragops.auth.access import operator_access
from ragops.config import Settings
from ragops.db.tables import DEFAULT_TENANT_ID
from ragops.db.tenancy import tenant_scope
from ragops.evaluation.candidates import draft_candidate, load_candidates, sample_chunks
from ragops.evaluation.corpus import load_manifest
from ragops.providers.gemini import UsageLimitError
from ragops.service import build_service

REPO_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_OUT = REPO_ROOT / "eval" / "datasets" / "candidates" / "golden_v1_candidates.jsonl"
DEFAULT_MANIFEST = REPO_ROOT / "eval" / "corpus_manifest.csv"


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Draft golden-set candidates for review.")
    parser.add_argument("--per-document", type=int, default=5, help="chunks drafted per document")
    parser.add_argument("--seed", type=int, default=0, help="the same seed picks the same chunks")
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT)
    parser.add_argument("--manifest", type=Path, default=DEFAULT_MANIFEST)
    arguments = parser.parse_args(argv)

    service = build_service(Settings())
    # Uploads are stored under their own file name; the manifest gives the corpus path.
    corpus_by_filename = {}
    for entry in load_manifest(arguments.manifest):
        corpus_by_filename[Path(entry.file).name] = entry

    ready_ids = set()
    for record in service.list_documents(operator_access()):
        if record.status == "ready" and record.filename in corpus_by_filename:
            ready_ids.add(record.id)
    corpus_chunks = []
    with tenant_scope(DEFAULT_TENANT_ID):  # the operator's tenant, for Row-Level Security
        for chunk in service.vector_index.all_chunks():
            if chunk.document_id in ready_ids:
                corpus_chunks.append(chunk)

    already_drafted = set()
    for candidate in load_candidates(arguments.out):
        already_drafted.add(candidate.chunk_id)
    to_draft = []
    for chunk in sample_chunks(corpus_chunks, arguments.per_document, arguments.seed):
        if chunk.id not in already_drafted:
            to_draft.append(chunk)
    print(
        f"{len(ready_ids)} ready corpus documents; {len(to_draft)} chunks to draft,"
        f" {len(already_drafted)} drafted before."
    )

    arguments.out.parent.mkdir(parents=True, exist_ok=True)
    counts = {"pending": 0, "dropped": 0}
    with open(arguments.out, "a", encoding="utf-8") as out_file:
        for position, chunk in enumerate(to_draft, start=1):
            entry = corpus_by_filename[chunk.filename]
            try:
                candidate = draft_candidate(
                    chunk, entry.file, entry.department, service.generate_json
                )
            except UsageLimitError as error:
                print(f"Stopping: {error}")
                print("Run the same command again after the limit resets; it carries on.")
                return 1
            out_file.write(candidate.model_dump_json() + "\n")
            out_file.flush()  # a stop or crash keeps every draft written so far
            counts[candidate.status] += 1
            # Only ids and status: chunk text and drafts are document text, never printed.
            print(f"[{position}/{len(to_draft)}] {chunk.id}: {candidate.status}")

    print(f"\n{counts['pending']} pending, {counts['dropped']} dropped. Written to {arguments.out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
