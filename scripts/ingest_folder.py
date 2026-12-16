"""Ingests every PDF in a folder, and in its subfolders, into RAGOps.

Run from the repo root:
    uv run python scripts/ingest_folder.py ~/RAGOps-corpus/hr

Each file prints one line. A file that is already ingested is skipped without any API call.
The script exits with status 1 if any file failed, and stops at a daily limit (the budget, or
Gemini's free-tier quota of 1,000 embedded texts per day); running it again resumes.
"""

import argparse
import sys
from pathlib import Path

from ragops.auth.access import operator_access
from ragops.config import Settings
from ragops.providers.gemini import EMBEDDING_CALL_KIND, UsageLimitError
from ragops.service import build_service


# Describes a ready document in one line: size, chunks, time taken, and what its calls
# (embeddings, and vision when OCR or figures are on) would cost at paid-tier prices, in all
# and per page.
def describe_ingested(result, cost_usd: float) -> str:
    record = result.record
    seconds = sum(result.stage_seconds.values())
    cost_per_page = cost_usd / max(record.page_count, 1)
    return (
        f"ready    {record.page_count} pages, {record.chunk_count} chunks,"
        f" {result.empty_pages} empty pages, {seconds:.1f}s,"
        f" ${cost_usd:.4f} (${cost_per_page:.6f} a page)"
    )


def main() -> int:
    parser = argparse.ArgumentParser(description="Ingest every PDF in a folder into RAGOps.")
    parser.add_argument("folder", type=Path, help="folder to search for PDFs, subfolders included")
    arguments = parser.parse_args()

    folder = arguments.folder.expanduser()
    if not folder.is_dir():
        print(f"error: {folder} is not a folder")
        return 2
    pdf_paths = sorted(folder.rglob("*.pdf", case_sensitive=False))
    print(f"{len(pdf_paths)} PDFs in {folder}")
    print("Free tier: Google may use what is sent. Use public documents until billing is on.")

    service = build_service(Settings())
    requests_before = service.usage_ledger.calls_today(EMBEDDING_CALL_KIND)
    spent_before = service.usage_ledger.spent_today_usd()

    counts = {"ingested": 0, "skipped": 0, "failed": 0}
    pages_ingested = 0
    for position, pdf_path in enumerate(pdf_paths, start=1):
        label = f"[{position}/{len(pdf_paths)}] {pdf_path.relative_to(folder)}"
        # shortcut: the cost is the ledger's change, so another process spending at the same
        # time (the API) is counted here too; measure with nothing else running.
        spent_before_file = service.usage_ledger.spent_today_usd()
        try:
            result = service.ingest(operator_access(), pdf_path, pdf_path.name)
        except UsageLimitError as error:
            print(f"{label}: FAILED  {error}")
            print("Stopping: a daily limit is reached, so every remaining file would fail.")
            print("Run the same command again after it resets; failed files are retried.")
            counts["failed"] += 1
            break
        except Exception as error:  # report the file and carry on with the next one
            print(f"{label}: FAILED  {type(error).__name__}: {error}")
            counts["failed"] += 1
            continue

        if result.ingested:
            cost_usd = service.usage_ledger.spent_today_usd() - spent_before_file
            print(f"{label}: {describe_ingested(result, cost_usd)}")
            counts["ingested"] += 1
            pages_ingested += result.record.page_count
        else:
            print(f"{label}: skipped  already {result.record.status}")
            counts["skipped"] += 1

    requests_this_run = service.usage_ledger.calls_today(EMBEDDING_CALL_KIND) - requests_before
    spent_this_run = service.usage_ledger.spent_today_usd() - spent_before
    print(
        f"\n{counts['ingested']} ingested, {counts['skipped']} skipped, {counts['failed']} failed."
        f" Embedding requests this run: {requests_this_run},"
        f" estimated paid-tier cost ${spent_this_run:.4f}"
        f" (${spent_this_run / max(pages_ingested, 1):.6f} a page ingested)."
    )
    return 1 if counts["failed"] else 0


if __name__ == "__main__":
    sys.exit(main())
