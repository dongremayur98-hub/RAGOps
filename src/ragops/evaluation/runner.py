"""The evaluation runner: one command runs a whole experiment from a TOML config (M2.5).

    uv run python scripts/run_eval.py --config eval/configs/baseline-vector.toml

A run folder eval/runs/<UTC time>_<name>_<config hash>/ holds:
- config.json: the config and every resolved setting, without the API key (committed)
- environment.json: git commit and dirty flag, package versions, dataset hash (committed)
- summary.json: aggregate metrics, p50/p95 latency, tokens and cost (committed)
- items.jsonl: one row per item with retrieved ids, the answer and verdicts (ignored by git)

Rows are appended as soon as each item is done, so an interrupted run keeps its work. A cost
cap, call cap or Google's daily quota stops the run cleanly with "complete": false, and
--resume <run folder> continues it, skipping the items already done. Judge verdicts are
cached (judge_cache.py), so a resumed or repeated run never pays twice for one.

Modes: "retrieval" (answerable items, one query embedding each), "answers" (every item:
retrieval plus at most one LLM call), "judged" (answers plus up to two judge calls each).
"""

import hashlib
import json
import platform
import subprocess
import time
import tomllib
from contextlib import contextmanager
from dataclasses import dataclass
from datetime import UTC, datetime
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field

from ragops.agents.budget import AgentBudgetExceededError
from ragops.auth.access import operator_access
from ragops.config import Settings
from ragops.evaluation.answer_judges import (
    JUDGE_PROMPT_VERSION,
    AnswerJudgement,
    JudgeOutputError,
    judge_answer,
)
from ragops.evaluation.answer_metrics import answer_metrics, citations_are_valid, context_metrics
from ragops.evaluation.answer_store import AnswerStore
from ragops.evaluation.golden import GoldenItem, load_golden_items
from ragops.evaluation.judge_cache import JudgeCache, judge_cache_key
from ragops.evaluation.retrieval_metrics import (
    averages,
    item_metrics,
    latency_percentiles,
    mean,
)
from ragops.evaluation.runs import describe_run, indexed_filenames
from ragops.generation.prompts import source_id
from ragops.models import Answer
from ragops.providers.gemini import PROVIDER_UNAVAILABLE_ERRORS, UsageLimitError
from ragops.service import RagService

# Settings an experiment may not change: secrets and where the data lives. They stay in the
# environment; a config describes only the setup it tests, and a snapshot never holds a secret.
FORBIDDEN_OVERRIDES = {"gemini_api_key", "cohere_api_key", "database_url", "data_dir"}
SECRET_SETTINGS = {"gemini_api_key", "cohere_api_key", "database_url"}

# Package versions recorded with every run, because an upgrade can move results.
RECORDED_PACKAGES = (
    "chromadb",
    "google-genai",
    "llama-index-core",
    "llama-index-retrievers-bm25",
    "pymupdf",
    "pydantic",
)

# Correctness as a number, so it can be averaged and compared between runs.
CORRECTNESS_SCORES = {"correct": 1.0, "partially_correct": 0.5, "incorrect": 0.0}


class EvalConfig(BaseModel):
    """One experiment, as written in eval/configs/<name>.toml. Unknown keys are errors."""

    model_config = ConfigDict(extra="forbid")

    name: str = Field(pattern=r"^[a-z0-9][a-z0-9.-]*$")
    description: str = ""
    dataset: Path
    # "dev" for tuning; "test" only for end-of-phase decisions; "all" for golden_v0 (no split).
    split: Literal["dev", "test", "all"] = "dev"
    mode: Literal["retrieval", "answers", "judged"] = "retrieval"
    # Overrides of Settings fields, for example retrieval_strategy = "bm25".
    settings: dict[str, Any] = Field(default_factory=dict)


@dataclass(frozen=True)
class RunOutcome:
    """Where a run was written, and whether every item was done."""

    folder: Path
    complete: bool
    summary: dict


# Reads and validates a TOML config.
def load_config(path: Path) -> EvalConfig:
    with open(path, "rb") as config_file:
        return EvalConfig(**tomllib.load(config_file))


# The settings a run uses: the base settings with the config's overrides, validated again,
# so an override that breaks a rule (for example fusion_candidates < retrieval_top_k) fails
# before any API call.
def resolve_settings(base: Settings, overrides: dict[str, Any]) -> Settings:
    forbidden = sorted(FORBIDDEN_OVERRIDES & overrides.keys())
    if forbidden:
        raise ValueError(f"an evaluation config may not set {forbidden}")
    unknown = sorted(overrides.keys() - Settings.model_fields.keys())
    if unknown:
        raise ValueError(f"unknown setting(s) {unknown}; see .env.example for the names")
    values = base.model_dump()
    values.update(overrides)
    return Settings.model_validate(values)


# The config plus every resolved setting, minus the key: what config.json holds.
def config_snapshot(config: EvalConfig, settings: Settings) -> dict:
    return {
        "config": config.model_dump(mode="json"),
        "settings": settings.model_dump(mode="json", exclude=SECRET_SETTINGS),
    }


# The first 8 hex characters of the snapshot's SHA-256: equal hashes mean equal setups.
def config_hash(snapshot: dict) -> str:
    canonical = json.dumps(snapshot, sort_keys=True)
    return hashlib.sha256(canonical.encode()).hexdigest()[:8]


# Runs a git command in the current folder; None when git isn't available.
def _git(*arguments: str) -> str | None:
    try:
        completed = subprocess.run(
            ["git", *arguments], capture_output=True, text=True, check=True, timeout=10
        )
    except (OSError, subprocess.SubprocessError):
        return None
    return completed.stdout.strip()


# What else could change results: code version, packages and Python.
def environment_snapshot() -> dict:
    packages = {}
    for package in RECORDED_PACKAGES:
        try:
            packages[package] = version(package)
        except PackageNotFoundError:
            packages[package] = None
    status = _git("status", "--porcelain")
    return {
        "git_commit": _git("rev-parse", "HEAD"),
        "git_dirty": None if status is None else bool(status),
        "python": platform.python_version(),
        "packages": packages,
    }


# The items a config selects: one split, or all of them.
def select_items(items: list[GoldenItem], split: str) -> list[GoldenItem]:
    if split == "all":
        return list(items)
    selected = [item for item in items if item.split == split]
    if not selected:
        raise ValueError(f"no items with split '{split}' (golden_v0 has no splits: use 'all')")
    return selected


# Judges one answer, or reuses the cached verdict. Returns the judgement and whether it came
# from the cache (a cached verdict cost nothing in this run).
def _judge(item, answer, judge_json, judge_cache, judge_model) -> tuple[AnswerJudgement, bool]:
    key = judge_cache_key(
        judge_model, JUDGE_PROMPT_VERSION, item.question, item.reference_answer, answer
    )
    cached = judge_cache.get(key)
    if cached is not None:
        return AnswerJudgement.model_validate_json(cached), True
    judgement = judge_answer(item.question, item.reference_answer, answer, judge_json)
    judge_cache.put(key, judgement.model_dump_json())
    return judgement, False


# The answer recorded for a question that used up the agent's budget: no answer (so an
# answerable item counts as missed), with the tokens and cost spent before it stopped.
def _budget_failure(error: AgentBudgetExceededError) -> Answer:
    return Answer(
        answer_found=False,
        sentences=[],
        citations=[],
        sources=[],
        abstain_reason="budget_exceeded",
        citation_problems=[],
        prompt_version="",
        input_tokens=error.input_tokens,
        output_tokens=error.output_tokens,
        cost_usd=error.cost_usd,
    )


# Marks an error with the stage of the item it came from, so a stopped run can say where it
# stopped. The error itself is re-raised unchanged. Stages: "retrieve" (retrieval mode),
# "answer" (the question's embedding, retrieval and the answer call together) and "judge".
@contextmanager
def _stage(name: str):
    try:
        yield
    except Exception as error:
        if not hasattr(error, "evaluation_stage"):
            error.evaluation_stage = name
        raise


# Evaluates one item and returns its row. Raises UsageLimitError when a cap or quota stops it.
def evaluate_item(
    service: RagService,
    item: GoldenItem,
    mode: str,
    indexed: set[str],
    judge_json=None,
    judge_cache: JudgeCache | None = None,
    answer_store: AnswerStore | None = None,
) -> dict:
    row = {"id": item.id, "type": item.type, "split": item.split, "answerable": item.answerable}
    answer = None
    if mode == "retrieval":
        with _stage("retrieve"):
            retrieved, stage_seconds = service.retrieve(
                operator_access(), item.question, history=item.history or None
            )
    else:
        try:
            # A resumed run reuses an answer it already paid for (its judge call had failed).
            saved = answer_store.get(item.id, item.question) if answer_store else None
            if saved is not None:
                answer, retrieved, stage_seconds = saved
            else:
                with _stage("answer"):
                    answer, retrieved, stage_seconds = service.ask_with_details(
                        operator_access(), item.question, history=item.history or None
                    )
                if answer_store is not None:
                    answer_store.put(item.id, item.question, (answer, retrieved, stage_seconds))
        except AgentBudgetExceededError as error:
            answer, retrieved, stage_seconds = _budget_failure(error), [], {}
            row["budget_exceeded"] = error.limit

    row["retrieved"] = [chunk.chunk_id for chunk in retrieved]
    row["similarities"] = [round(chunk.similarity, 4) for chunk in retrieved]
    if item.answerable:
        row["evidence_indexed"] = all(
            Path(evidence.file).name in indexed for evidence in item.evidence
        )
        row["metrics"] = item_metrics(retrieved, item.evidence)

    if answer is not None:
        precision, recall = context_metrics(item, answer)
        top_similarity = None
        if answer.sources:
            top_similarity = round(max(chunk.similarity for chunk in answer.sources), 4)
        row.update(
            {
                "answer_found": answer.answer_found,
                "abstain_reason": answer.abstain_reason,
                "sentences": [
                    {"text": sentence.text, "source_ids": sentence.source_ids}
                    for sentence in answer.sentences
                ],
                "cited_chunk_ids": [citation.chunk_id for citation in answer.citations],
                # The context the model saw, for human labeling (M2.4). Document text: this
                # is why items.jsonl is ignored by git.
                "sources": [
                    {
                        "source_id": source_id(position),
                        "chunk_id": chunk.chunk_id,
                        "filename": chunk.filename,
                        "page_number": chunk.page_number,
                        "text": chunk.text,
                    }
                    for position, chunk in enumerate(answer.sources)
                ],
                "citations_valid": citations_are_valid(answer) if answer.answer_found else None,
                "citation_problems": answer.citation_problems,
                "top_similarity": top_similarity,
                "context_precision": precision,
                "context_recall": recall,
                "input_tokens": answer.input_tokens,
                "output_tokens": answer.output_tokens,
                "cost_usd": answer.cost_usd,
                "trace_id": answer.trace_id,
            }
        )

    if mode == "judged" and answer is not None and answer.answer_found:
        started = time.perf_counter()
        try:
            with _stage("judge"):
                judgement, cached = _judge(
                    item, answer, judge_json, judge_cache, service.settings.judge_model
                )
            row["judgement"] = judgement.model_dump()
            row["judge_cached"] = cached
        except JudgeOutputError as error:  # a broken verdict is recorded, never scored
            row["judge_error"] = str(error)
        stage_seconds["judge"] = time.perf_counter() - started

    stage_seconds["total"] = sum(stage_seconds.values())
    row["stage_seconds"] = {name: round(value, 4) for name, value in stage_seconds.items()}
    return row


# Averages of the judge metrics over the judged rows; None where nothing was judged.
def judge_metrics(rows: list[dict]) -> dict:
    judgements = [row["judgement"] for row in rows if row.get("judgement")]

    def rounded_mean(values):
        value = mean(values)
        return None if value is None else round(value, 4)

    correctness_counts = {}
    for judgement in judgements:
        if judgement["correctness"] is not None:
            grade = judgement["correctness"]
            correctness_counts[grade] = correctness_counts.get(grade, 0) + 1
    return {
        "judged": len(judgements),
        "judge_errors": sum(1 for row in rows if row.get("judge_error")),
        "faithfulness": rounded_mean([judgement["faithfulness"] for judgement in judgements]),
        "citation_accuracy": rounded_mean(
            [judgement["citation_accuracy"] for judgement in judgements]
        ),
        "correctness_score": rounded_mean(
            [
                CORRECTNESS_SCORES[judgement["correctness"]]
                for judgement in judgements
                if judgement["correctness"] is not None
            ]
        ),
        "correctness_counts": correctness_counts,
        "relevance": rounded_mean(
            [judgement["relevance"] for judgement in judgements if judgement["relevance"]]
        ),
        "numbers_match": rounded_mean(
            [
                1.0 if judgement["numbers_match"] else 0.0
                for judgement in judgements
                if judgement["numbers_match"] is not None
            ]
        ),
        "prompt_version": JUDGE_PROMPT_VERSION,
    }


# The aggregate numbers of a run from its rows.
def summarize(rows: list[dict], mode: str) -> dict:
    scored = [row for row in rows if "metrics" in row]
    by_type = {}
    for question_type in sorted({row["type"] for row in scored}):
        by_type[question_type] = averages([row for row in scored if row["type"] == question_type])
    seconds_p50, seconds_p95 = latency_percentiles(rows)
    summary = {
        "items_done": len(rows),
        "items_with_evidence_not_indexed": sum(1 for row in scored if not row["evidence_indexed"]),
        "retrieval": {"overall": averages(scored), "by_type": by_type},
        "seconds_p50": seconds_p50,
        "seconds_p95": seconds_p95,
    }
    if mode != "retrieval":
        summary["answers"] = answer_metrics(rows)
        answer_cost = sum(row["cost_usd"] for row in rows)
        judge_cost = 0.0
        for row in rows:
            if row.get("judgement") and not row.get("judge_cached"):
                judge_cost += row["judgement"]["cost_usd"]
        summary["cost_usd"] = {
            "answers": round(answer_cost, 6),
            "judges": round(judge_cost, 6),
            "per_item": round((answer_cost + judge_cost) / len(rows), 6) if rows else None,
        }
        summary["tokens"] = {
            "input": sum(row["input_tokens"] for row in rows),
            "output": sum(row["output_tokens"] for row in rows),
        }
    if mode == "judged":
        summary["judges"] = judge_metrics(rows)
    return summary


# Reads a run's rows; an unfinished last line (a crash mid-write) is dropped.
def read_rows(items_path: Path) -> list[dict]:
    rows = []
    if not items_path.exists():
        return rows
    for line in items_path.read_text(encoding="utf-8").splitlines():
        try:
            rows.append(json.loads(line))
        except json.JSONDecodeError:
            break
    return rows


# The upper bound of API calls a run will make, so its cost is known before it starts.
def planned_calls(items: list[GoldenItem], mode: str) -> dict:
    asked = items if mode != "retrieval" else [item for item in items if item.answerable]
    return {
        "items": len(asked),
        "query_embeddings_at_most": len(asked),
        "answer_calls_at_most": 0 if mode == "retrieval" else len(asked),
        "judge_calls_at_most": 2 * len(asked) if mode == "judged" else 0,
    }


# Runs (or resumes) an experiment and writes its folder. service must already use the
# resolved settings. judge_json and judge_cache are needed only in "judged" mode.
def run_evaluation(
    config: EvalConfig,
    *,
    service: RagService,
    runs_dir: Path,
    judge_json=None,
    judge_cache: JudgeCache | None = None,
    resume_folder: Path | None = None,
    log=print,
) -> RunOutcome:
    if config.mode == "judged" and (judge_json is None or judge_cache is None):
        raise ValueError("a judged run needs judge_json and a judge_cache")
    settings = service.settings
    snapshot = config_snapshot(config, settings)
    digest = config_hash(snapshot)

    if resume_folder is None:
        run_id = f"{datetime.now(UTC):%Y%m%dT%H%M%SZ}_{config.name}_{digest}"
        folder = runs_dir / run_id
        folder.mkdir(parents=True, exist_ok=False)
        (folder / "config.json").write_text(json.dumps(snapshot, indent=2) + "\n")
        (folder / "environment.json").write_text(
            json.dumps(environment_snapshot(), indent=2) + "\n"
        )
    else:
        folder = resume_folder
        run_id = folder.name
        saved = json.loads((folder / "config.json").read_text())
        if config_hash(saved) != digest:
            raise ValueError(
                f"{folder} was run with a different config or settings; start a new run instead"
            )

    items = select_items(load_golden_items(config.dataset), config.split)
    if config.mode == "retrieval":
        items = [item for item in items if item.answerable]
    items_path = folder / "items.jsonl"
    # Only a judged item has a paid step after the answer that can fail, so only judged runs
    # keep answers for --resume.
    answer_store = AnswerStore(folder / "answers.jsonl") if config.mode == "judged" else None
    rows = read_rows(items_path)
    done_ids = {row["id"] for row in rows}
    indexed = indexed_filenames(service)

    stopped_by = None
    with open(items_path, "a", encoding="utf-8") as items_file:
        for item in items:
            if item.id in done_ids:
                continue
            try:
                row = evaluate_item(
                    service, item, config.mode, indexed, judge_json, judge_cache, answer_store
                )
            except (UsageLimitError, *PROVIDER_UNAVAILABLE_ERRORS) as error:
                # A cap, the daily quota, or Gemini being unavailable after its retries: keep
                # what is done, write the summary and let --resume continue later.
                stage = getattr(error, "evaluation_stage", "unknown")
                stopped_by = f"{item.id} ({stage}): {type(error).__name__}: {error}"
                log(f"stopped at {stopped_by}")
                break
            items_file.write(json.dumps(row, ensure_ascii=False) + "\n")
            items_file.flush()  # on disk now, so a crash keeps this item
            rows.append(row)

    complete = stopped_by is None
    summary = describe_run(service, settings, config.dataset, config.mode)
    summary.update(
        {
            "run_id": run_id,
            "name": config.name,
            "config_hash": digest,
            "mode": config.mode,
            "split": config.split,
            "items_selected": len(items),
            "complete": complete,
            "stopped_by": stopped_by,
            **summarize(rows, config.mode),
        }
    )
    (folder / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    return RunOutcome(folder=folder, complete=complete, summary=summary)
