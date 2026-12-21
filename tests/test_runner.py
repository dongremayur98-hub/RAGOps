"""Tests for the evaluation runner (M2.5) with real storage and fake Gemini parts."""

import json
from pathlib import Path

import httpx
import httpx2
import pytest
from google.genai import errors
from pydantic import ValidationError

from ragops.agents.budget import AgentBudgetExceededError
from ragops.auth.access import operator_access
from ragops.config import Settings
from ragops.evaluation.answer_judges import (
    AnswerVerdict,
    ClaimCheck,
    GroundingVerdict,
    PairCheck,
)
from ragops.evaluation.golden import GoldenItem, load_golden_items, write_golden_items
from ragops.evaluation.judge_cache import JudgeCache
from ragops.evaluation.runner import (
    EvalConfig,
    config_hash,
    config_snapshot,
    load_config,
    planned_calls,
    resolve_settings,
    run_evaluation,
    select_items,
)
from ragops.providers.gemini import CallCapExceededError, GenerationResult

OPERATOR = operator_access()

LEAVE_TEXT = "Employees accrue annual leave every month."
PAYROLL_TEXT = "Payroll taxes are withheld from every paycheck."


def item(item_id, question, page, split="dev", answerable=True):
    return GoldenItem(
        id=item_id,
        question=question,
        answerable=answerable,
        reference_answer="Leave accrues every month." if answerable else "",
        evidence=[{"file": "hr/leave.pdf", "page": page, "quote": question}] if answerable else [],
        department="hr",
        type="factoid" if answerable else "unanswerable",
        difficulty="easy",
        source="human",
        reviewed=True,
        split=split,
    )


class FakeJudge:
    """Returns a fully supported, correct verdict and counts its calls."""

    def __init__(self):
        self.calls = 0

    def judge_json(self, prompt, schema, *, system_instruction):
        self.calls += 1
        if schema is GroundingVerdict:
            value = GroundingVerdict(
                claims=[ClaimCheck(claim="Leave accrues monthly.", supported=True)],
                pairs=[PairCheck(pair_id="P1", supports=True)],
            )
        else:
            value = AnswerVerdict(correctness="correct", relevance=5, reason="matches")
        return GenerationResult(value=value, input_tokens=50, output_tokens=10, cost_usd=0.001)


@pytest.fixture
def dataset(tmp_path):
    path = tmp_path / "golden.jsonl"
    items = [
        item("hr-001", LEAVE_TEXT, 2),
        item("hr-002", PAYROLL_TEXT, 1),
        item("hr-003", "What is the dress code?", 1, answerable=False),
        item("hr-004", LEAVE_TEXT, 2, split="test"),
    ]
    write_golden_items(path, items)
    return path


@pytest.fixture
def indexed_service(fake_service, make_pdf):
    fake_service.ingest(OPERATOR, make_pdf([PAYROLL_TEXT, LEAVE_TEXT]), "leave.pdf")
    return fake_service


def config(dataset, mode="retrieval", **settings):
    return EvalConfig(name="test-run", dataset=dataset, split="dev", mode=mode, settings=settings)


def test_load_config_reads_toml_and_rejects_unknown_keys(tmp_path):
    good = tmp_path / "good.toml"
    good.write_text('name = "bm25"\ndataset = "d.jsonl"\n[settings]\nretrieval_strategy = "bm25"\n')
    assert load_config(good).settings == {"retrieval_strategy": "bm25"}

    typo = tmp_path / "typo.toml"
    typo.write_text('name = "x"\ndataset = "d.jsonl"\nmodee = "retrieval"\n')
    with pytest.raises(ValidationError):
        load_config(typo)


def test_resolve_settings_validates_overrides_before_any_call(fake_service):
    base = fake_service.settings
    assert resolve_settings(base, {"retrieval_strategy": "bm25"}).retrieval_strategy == "bm25"
    with pytest.raises(ValueError, match="unknown"):
        resolve_settings(base, {"retreival_strategy": "bm25"})
    with pytest.raises(ValueError, match="may not set"):
        resolve_settings(base, {"gemini_api_key": "other"})
    with pytest.raises(ValueError, match="may not set"):
        resolve_settings(base, {"database_url": "postgresql+psycopg://u:p@h/db"})
    with pytest.raises(ValidationError):  # a rule across fields still holds
        resolve_settings(base, {"fusion_candidates": 3, "retrieval_top_k": 6})


def test_snapshot_never_holds_the_key_and_its_hash_follows_the_settings(dataset):
    settings = Settings(_env_file=None, gemini_api_key="secret-key")
    snapshot = config_snapshot(config(dataset), settings)

    assert "secret-key" not in json.dumps(snapshot)
    other = config_snapshot(config(dataset), settings.model_copy(update={"retrieval_top_k": 3}))
    assert config_hash(snapshot) != config_hash(other)


def test_select_items_by_split(dataset):
    from ragops.evaluation.golden import load_golden_items

    items = load_golden_items(dataset)
    assert [i.id for i in select_items(items, "dev")] == ["hr-001", "hr-002", "hr-003"]
    assert [i.id for i in select_items(items, "test")] == ["hr-004"]
    assert len(select_items(items, "all")) == 4


def test_planned_calls_bound_the_cost(dataset):
    from ragops.evaluation.golden import load_golden_items

    dev = select_items(load_golden_items(dataset), "dev")
    assert planned_calls(dev, "retrieval")["query_embeddings_at_most"] == 2  # answerable only
    assert planned_calls(dev, "judged") == {
        "items": 3,
        "query_embeddings_at_most": 3,
        "answer_calls_at_most": 3,
        "judge_calls_at_most": 6,
    }


def test_retrieval_run_writes_the_four_files(indexed_service, dataset, tmp_path):
    outcome = run_evaluation(config(dataset), service=indexed_service, runs_dir=tmp_path / "runs")

    names = sorted(path.name for path in outcome.folder.iterdir())
    assert names == ["config.json", "environment.json", "items.jsonl", "summary.json"]
    assert outcome.complete is True
    summary = json.loads((outcome.folder / "summary.json").read_text())
    assert summary["items_done"] == 2  # the unanswerable dev item is skipped in retrieval mode
    assert summary["retrieval"]["overall"]["hit@1"] == 1.0
    assert summary["indexed_documents"] == ["leave.pdf"]
    assert outcome.folder.name.endswith("_test-run_" + summary["config_hash"])


# Acceptance criterion: retrieval-only runs are deterministic.
def test_retrieval_runs_are_deterministic(indexed_service, dataset, tmp_path):
    first = run_evaluation(config(dataset), service=indexed_service, runs_dir=tmp_path / "a")
    second = run_evaluation(config(dataset), service=indexed_service, runs_dir=tmp_path / "b")

    assert first.summary["retrieval"] == second.summary["retrieval"]
    assert first.summary["config_hash"] == second.summary["config_hash"]


def test_answers_run_records_answer_metrics_and_cost(indexed_service, dataset, tmp_path):
    outcome = run_evaluation(
        config(dataset, mode="answers"), service=indexed_service, runs_dir=tmp_path
    )

    answers = outcome.summary["answers"]
    assert answers["citation_validity"] == 1.0
    assert answers["unanswerable_abstained"] == 1.0
    assert outcome.summary["cost_usd"]["answers"] == pytest.approx(0.0002)  # 2 answered x FakeLLM
    rows = [json.loads(line) for line in (outcome.folder / "items.jsonl").read_text().splitlines()]
    assert rows[0]["sentences"][0]["source_ids"] == ["S1"]
    assert rows[0]["sources"][0]["source_id"] == "S1"  # the context, for human labeling


def test_judged_run_scores_answers_and_reuses_cached_verdicts(indexed_service, dataset, tmp_path):
    judge = FakeJudge()
    cache = JudgeCache(tmp_path / "judge_cache.sqlite3")
    judged = config(dataset, mode="judged")

    first = run_evaluation(
        judged,
        service=indexed_service,
        runs_dir=tmp_path / "a",
        judge_json=judge.judge_json,
        judge_cache=cache,
    )
    calls_after_first = judge.calls
    second = run_evaluation(
        judged,
        service=indexed_service,
        runs_dir=tmp_path / "b",
        judge_json=judge.judge_json,
        judge_cache=cache,
    )

    assert calls_after_first == 4  # 2 answered items x 2 judge calls
    assert judge.calls == calls_after_first  # every verdict came from the cache
    assert first.summary["judges"]["faithfulness"] == 1.0
    assert first.summary["judges"]["correctness_score"] == 1.0
    assert first.summary["cost_usd"]["judges"] == pytest.approx(0.004)
    assert second.summary["cost_usd"]["judges"] == 0.0


def test_judged_run_needs_a_judge(indexed_service, dataset, tmp_path):
    with pytest.raises(ValueError, match="judge"):
        run_evaluation(config(dataset, mode="judged"), service=indexed_service, runs_dir=tmp_path)


# A cap stops the run cleanly, keeps what was done, and --resume finishes it without
# repeating an item.
# A question that uses up the agent's budget is a failed item, not a stopped run: it counts
# as missed when answerable, is not credited as a correct abstention when unanswerable, and
# keeps what it spent.
def test_an_over_budget_question_is_recorded_as_a_failed_item(indexed_service, dataset, tmp_path):
    real_ask = indexed_service.ask_with_details

    def ask(access, question, document_ids=None, history=None, **kwargs):
        if question != LEAVE_TEXT:  # hr-002 (answerable) and hr-003 (unanswerable)
            raise AgentBudgetExceededError("cost", 100, 20, 0.05)
        return real_ask(access, question, document_ids, history, **kwargs)

    indexed_service.ask_with_details = ask
    outcome = run_evaluation(
        config(dataset, mode="answers"), service=indexed_service, runs_dir=tmp_path
    )

    assert outcome.complete is True
    answers = outcome.summary["answers"]
    assert answers["budget_exceeded"] == 2
    assert answers["answerable_answered"] == 0.5
    assert answers["unanswerable_abstained"] is None  # the crash is not a correct abstention
    assert answers["abstain_reasons"] == {"budget_exceeded": 2}
    assert outcome.summary["cost_usd"]["answers"] > 0.1  # 2 x 0.05 spent before stopping
    rows = [json.loads(line) for line in (outcome.folder / "items.jsonl").read_text().splitlines()]
    assert [row.get("budget_exceeded") for row in rows] == [None, "cost", "cost"]
    assert rows[1]["metrics"]["hit@5"] == 0.0  # counted as a retrieval miss, not skipped


def test_a_cap_stops_the_run_and_resume_finishes_it(indexed_service, dataset, tmp_path):
    real_retrieve = indexed_service.retrieve
    questions = []

    def capped_retrieve(access, question, document_ids=None, history=None):
        questions.append(question)
        if len(questions) == 2:
            raise CallCapExceededError("daily cap reached")
        return real_retrieve(access, question, document_ids, history)

    indexed_service.retrieve = capped_retrieve
    stopped = run_evaluation(config(dataset), service=indexed_service, runs_dir=tmp_path)
    assert stopped.complete is False
    assert "CallCapExceededError" in stopped.summary["stopped_by"]
    assert stopped.summary["stopped_by"].startswith("hr-002 (retrieve): ")
    assert stopped.summary["items_done"] == 1

    resumed = run_evaluation(
        config(dataset), service=indexed_service, runs_dir=tmp_path, resume_folder=stopped.folder
    )
    assert resumed.complete is True
    assert resumed.summary["items_done"] == 2
    ids = [
        json.loads(line)["id"] for line in (stopped.folder / "items.jsonl").read_text().splitlines()
    ]
    assert ids == ["hr-001", "hr-002"]
    assert questions == [LEAVE_TEXT, PAYROLL_TEXT, PAYROLL_TEXT]  # hr-001 was not asked again


def overloaded_error():
    return errors.ServerError(
        503, {"error": {"code": 503, "message": "high demand", "status": "UNAVAILABLE"}}
    )


@pytest.mark.parametrize(
    "failure, expected_name",
    [
        (overloaded_error(), "ServerError"),
        (httpx.ConnectError("connection dropped"), "ConnectError"),
        # google-genai's own HTTP client is httpx2, whose errors are a separate class tree
        (httpx2.ReadTimeout("The read operation timed out"), "ReadTimeout"),
    ],
)
def test_an_unavailable_provider_stops_the_run_cleanly_and_resume_finishes_it(
    indexed_service, dataset, tmp_path, failure, expected_name
):
    real_retrieve = indexed_service.retrieve
    questions = []

    def failing_retrieve(access, question, document_ids=None, history=None):
        questions.append(question)
        if len(questions) == 2:
            raise failure  # Gemini's own retries are already used up when this arrives
        return real_retrieve(access, question, document_ids, history)

    indexed_service.retrieve = failing_retrieve
    stopped = run_evaluation(config(dataset), service=indexed_service, runs_dir=tmp_path)
    assert stopped.complete is False
    assert expected_name in stopped.summary["stopped_by"]
    assert stopped.summary["stopped_by"].startswith("hr-002 (retrieve): ")  # item and stage
    assert stopped.summary["items_done"] == 1  # hr-001 was kept
    assert (stopped.folder / "summary.json").exists()

    resumed = run_evaluation(
        config(dataset), service=indexed_service, runs_dir=tmp_path, resume_folder=stopped.folder
    )
    assert resumed.complete is True
    assert resumed.summary["items_done"] == 2


def test_the_stop_reason_names_the_answer_stage(indexed_service, dataset, tmp_path):
    def unavailable(access, question, document_ids=None, history=None, **kwargs):
        raise overloaded_error()

    indexed_service.ask_with_details = unavailable
    stopped = run_evaluation(
        config(dataset, mode="answers"), service=indexed_service, runs_dir=tmp_path
    )

    assert stopped.complete is False
    assert stopped.summary["stopped_by"].startswith("hr-001 (answer): ServerError")


def test_the_stop_reason_names_the_judge_stage(indexed_service, dataset, tmp_path):
    def unavailable_judge(prompt, schema, *, system_instruction):
        raise overloaded_error()

    stopped = run_evaluation(
        config(dataset, mode="judged"),
        service=indexed_service,
        runs_dir=tmp_path,
        judge_json=unavailable_judge,
        judge_cache=JudgeCache(tmp_path / "judge_cache.sqlite3"),
    )

    assert stopped.complete is False
    assert stopped.summary["stopped_by"].startswith("hr-001 (judge): ServerError")
    assert stopped.summary["items_done"] == 0


def test_resume_after_a_judge_failure_does_not_ask_the_model_again(
    indexed_service, dataset, tmp_path
):
    real_ask = indexed_service.ask_with_details
    asked = []

    def counting_ask(access, question, document_ids=None, history=None, **kwargs):
        asked.append(question)
        return real_ask(access, question, document_ids, history, **kwargs)

    indexed_service.ask_with_details = counting_ask
    judge = FakeJudge()
    cache = JudgeCache(tmp_path / "judge_cache.sqlite3")

    def unavailable_judge(prompt, schema, *, system_instruction):
        raise overloaded_error()

    stopped = run_evaluation(
        config(dataset, mode="judged"),
        service=indexed_service,
        runs_dir=tmp_path,
        judge_json=unavailable_judge,
        judge_cache=cache,
    )
    assert stopped.complete is False
    assert asked == [LEAVE_TEXT]  # hr-001 was answered, then its judge call failed

    resumed = run_evaluation(
        config(dataset, mode="judged"),
        service=indexed_service,
        runs_dir=tmp_path,
        resume_folder=stopped.folder,
        judge_json=judge.judge_json,
        judge_cache=cache,
    )

    assert resumed.complete is True
    assert asked == [LEAVE_TEXT, PAYROLL_TEXT, "What is the dress code?"]  # no repeat of hr-001
    assert resumed.summary["judges"]["judged"] == 2


def test_resume_refuses_a_changed_config(indexed_service, dataset, tmp_path):
    first = run_evaluation(config(dataset), service=indexed_service, runs_dir=tmp_path)
    indexed_service.settings = indexed_service.settings.model_copy(update={"retrieval_top_k": 3})

    with pytest.raises(ValueError, match="different config"):
        run_evaluation(
            config(dataset), service=indexed_service, runs_dir=tmp_path, resume_folder=first.folder
        )


# Every committed config loads, resolves its settings and names a dataset that exists, so a
# typo fails here rather than at the start of a paid run.
@pytest.mark.parametrize("config_path", sorted(Path("eval/configs").glob("*.toml")), ids=str)
def test_every_committed_config_is_valid(config_path):
    config = load_config(config_path)

    # What the environment supplies for the configs that need it (Cohere, PostgreSQL).
    base = Settings(
        _env_file=None,
        gemini_api_key="fake-key",
        cohere_api_key="fake-key",
        database_url="postgresql+psycopg://ragops@localhost/ragops",
    )
    resolve_settings(base, config.settings)
    assert load_golden_items(config.dataset)
    assert select_items(load_golden_items(config.dataset), config.split)
