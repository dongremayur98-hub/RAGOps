"""Runs one evaluation experiment from a TOML config, or resumes a stopped one.

    uv run python scripts/run_eval.py --config eval/configs/baseline-vector.toml
    uv run python scripts/run_eval.py --config eval/configs/baseline-vector.toml --dry-run
    uv run python scripts/run_eval.py --resume eval/runs/<run folder>

Needs the key (except --dry-run). It prints the most API calls the run can make before it
starts. A cap or Google's daily quota stops it cleanly; resume it after the reset.
Exit status: 0 complete, 2 stopped early (resumable).
"""

import argparse
import json
import sys
from pathlib import Path

from ragops.config import Settings
from ragops.evaluation.golden import load_golden_items
from ragops.evaluation.judge_cache import JudgeCache
from ragops.evaluation.runner import (
    EvalConfig,
    load_config,
    planned_calls,
    resolve_settings,
    run_evaluation,
    select_items,
)
from ragops.providers.gemini import GeminiProvider, build_client
from ragops.service import build_service
from ragops.storage.embedding_cache import EmbeddingCache


# Prints the headline numbers of a summary.
def print_summary(summary: dict) -> None:
    overall = summary["retrieval"]["overall"]
    print(f"items done: {summary['items_done']} of {summary['items_selected']}")
    if overall["items"]:
        print(
            "retrieval: "
            + ", ".join(f"{name} {overall[name]}" for name in ("hit@1", "hit@5", "mrr"))
        )
    if "answers" in summary:
        answers = summary["answers"]
        print(
            f"answers: citation validity {answers['citation_validity']}, "
            f"unanswerable abstained {answers['unanswerable_abstained']}, "
            f"context precision {answers['context_precision']}"
        )
        print(f"cost: {summary['cost_usd']}")
    if "judges" in summary:
        judges = summary["judges"]
        print(
            f"judges (untrusted until M2.4 agreement): faithfulness {judges['faithfulness']}, "
            f"correctness {judges['correctness_score']}, relevance {judges['relevance']}"
        )
    p50 = summary["seconds_p50"].get("total")
    p95 = summary["seconds_p95"].get("total")
    print(f"seconds p50 {p50}, p95 {p95}")


def main() -> int:
    parser = argparse.ArgumentParser(description="Run an evaluation experiment.")
    parser.add_argument("--config", type=Path, help="eval/configs/<name>.toml")
    parser.add_argument("--resume", type=Path, help="a run folder that stopped early")
    parser.add_argument("--runs-dir", type=Path, default=Path("eval/runs"))
    parser.add_argument("--dry-run", action="store_true", help="print the plan, call nothing")
    arguments = parser.parse_args()
    if (arguments.config is None) == (arguments.resume is None):
        parser.error("give exactly one of --config and --resume")

    if arguments.resume is not None:
        saved = json.loads((arguments.resume / "config.json").read_text())
        config = EvalConfig(**saved["config"])
    else:
        config = load_config(arguments.config)

    items = select_items(load_golden_items(config.dataset), config.split)
    print(f"{config.name}: mode {config.mode}, split {config.split}")
    print(f"at most: {planned_calls(items, config.mode)}")
    if arguments.dry_run:
        return 0

    settings = resolve_settings(Settings(), config.settings)
    service = build_service(settings)
    judge_json = None
    judge_cache = None
    if config.mode == "judged":
        provider = GeminiProvider(
            build_client(settings),
            settings,
            service.usage_ledger,
            EmbeddingCache(settings.data_dir / "embedding_cache.sqlite3"),
        )
        judge_json = provider.judge_json
        judge_cache = JudgeCache(settings.data_dir / "judge_cache.sqlite3")

    outcome = run_evaluation(
        config,
        service=service,
        runs_dir=arguments.runs_dir,
        judge_json=judge_json,
        judge_cache=judge_cache,
        resume_folder=arguments.resume,
    )
    print_summary(outcome.summary)
    print(f"written to {outcome.folder}")
    if not outcome.complete:
        print(f"stopped early; after the reset run: --resume {outcome.folder}")
        return 2
    return 0


if __name__ == "__main__":
    sys.exit(main())
