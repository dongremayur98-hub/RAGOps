"""Tests for scripts/experiment_report.py and the chat page's retrieval details."""

import importlib.util
import json
from pathlib import Path

SCRIPT_PATH = Path(__file__).parent.parent / "scripts" / "experiment_report.py"


def load_script():
    spec = importlib.util.spec_from_file_location("experiment_report", SCRIPT_PATH)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def summary(name, dataset="a" * 64, **extra):
    values = {
        "run_id": f"20261216T000000Z_{name}_00000000",
        "name": name,
        "mode": "retrieval",
        "split": "dev",
        "dataset_sha256": dataset,
        "indexed_documents": ["a.pdf"],
        "retrieval_strategy": "vector",
        "chunker": "sentence",
        "chunk_size_tokens": 512,
        "chunk_overlap_tokens": 64,
        "items_done": 12,
        "retrieval": {"overall": {"hit@5": 0.75, "mrr": 0.5, "recall@5": 0.6}},
        "seconds_p50": {"total": 0.2},
        "seconds_p95": {"total": 0.4},
        "complete": True,
    }
    values.update(extra)
    return values


def test_rows_describe_the_setup_and_the_numbers():
    script = load_script()
    row = script.row_for(
        summary("hybrid-relative-0.3", retrieval_strategy="hybrid_relative", fusion_alpha=0.3)
    )

    assert row[0] == "hybrid-relative-0.3"
    assert row[1] == "hybrid_relative, alpha 0.3, sentence-512-64"
    assert row[4:7] == ["0.750", "0.500", "0.600"]
    assert row[-1] == "-"  # a retrieval run has no answer cost


def test_runs_on_different_datasets_go_in_different_tables(tmp_path):
    script = load_script()
    report = script.build_report(
        [summary("baseline-vector"), summary("bm25"), summary("other", dataset="b" * 64)]
    )

    assert report.count("## Dataset") == 2
    assert "| baseline-vector |" in report and "| bm25 |" in report


def test_incomplete_runs_are_marked(tmp_path):
    row = load_script().row_for(summary("bm25", complete=False))
    assert row[0] == "bm25 (incomplete)"


def test_only_runner_runs_are_read(tmp_path):
    runner_run = tmp_path / "20261216T000000Z_bm25_00000000"
    runner_run.mkdir()
    (runner_run / "summary.json").write_text(json.dumps(summary("bm25")))
    (runner_run / "config.json").write_text("{}")
    old_script_run = tmp_path / "20261215T000000Z-retrieval"
    old_script_run.mkdir()
    (old_script_run / "summary.json").write_text("{}")

    assert [s["name"] for s in load_script().load_summaries(tmp_path)] == ["bm25"]


def test_retrieval_details_show_the_setup_and_a_skipped_reranker():
    from ragops.config import Settings
    from ragops.presentation import retrieval_details

    settings = Settings(
        _env_file=None, gemini_api_key="k", retrieval_strategy="hybrid_relative", fusion_alpha=0.3
    )

    lines = retrieval_details(settings, {"embed_query": 0.1, "rerank_skipped": 0.5})

    assert lines[0] == "strategy: hybrid_relative (alpha 0.3)"
    assert any("reranking was skipped" in line for line in lines)
    assert "embed_query: 0.100 s" in lines
    assert lines[-1] == "total: 0.600 s"
