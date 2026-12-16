"""Asks RAGOps one question from the command line and prints the answer as plain text.

Run from the repo root (needs the key; one query embedding and at most one LLM call):
    uv run python scripts/ask.py "How many weeks of FMLA leave can an employee take?"
"""

import argparse
import sys

from ragops.auth.access import operator_access
from ragops.config import Settings
from ragops.presentation import source_lines
from ragops.service import build_service


def main() -> int:
    parser = argparse.ArgumentParser(description="Ask RAGOps a question.")
    parser.add_argument("question")
    parser.add_argument(
        "--document-id", action="append", dest="document_ids", help="search only this document"
    )
    arguments = parser.parse_args()

    service = build_service(Settings())
    answer = service.ask(operator_access(), arguments.question, document_ids=arguments.document_ids)

    if answer.answer_found:
        for sentence in answer.sentences:
            print(f"{sentence.text} [{', '.join(sentence.source_ids)}]")
        print("\nSources:")
        for line in source_lines(answer):
            print(f"  {line}")
    else:
        print(f"I don't know: the documents don't answer this ({answer.abstain_reason}).")
    if answer.citation_problems:
        print(f"\nFlagged: {len(answer.citation_problems)} citation(s) removed by validation.")
    print(f"\ntrace {answer.trace_id} | est. paid-tier cost ${answer.cost_usd:.6f}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
