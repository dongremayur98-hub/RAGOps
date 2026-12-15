# 0011. Evaluation configs in TOML, read with the standard library

- **Status:** Accepted
- **Date:** 2026-12-15

## Context
From Phase 2, each experiment is described by a config file in `eval/configs/`: the dataset, the split, the retrieval and generation settings, and the judges. Each run records a snapshot of the config it used (ADR-0008). The blueprint left the format open: PyYAML, or TOML through the standard library's `tomllib`, to be decided in M2.1. The repo already uses TOML for `pyproject.toml` and `.streamlit/config.toml`, and a test already reads the Streamlit config with `tomllib`.

## Decision
- Experiment configs are **TOML**, read with **`tomllib`** (Python 3.11+, no new dependency).
- The resolved config is written into each run as **JSON** with the standard library's `json`, so writing configs needs no TOML writer either.
- Configs are validated with pydantic, like `Settings` and the golden set, so a typo fails before any API call.

## Alternatives considered
- **YAML (PyYAML):** a familiar format for experiment configs, but a new dependency. It has implicit typing traps: `no` and `off` become `false`, and `1e3` stays a string. Its safe and unsafe loaders also have to be chosen with care.
- **JSON configs:** no new dependency, but no comments, and comments are where an experiment's reasoning goes.
- **Python files as configs:** flexible, but a config could run code, and it can't be diffed as plain data.

## Consequences
- **Easier:** no dependency; one config format across the repo; comments in configs; no implicit typing traps.
- **Harder:** `tomllib` only reads, so tools can't rewrite a config in place. Nothing needs that: snapshots are JSON. Deeply nested tables are clumsier in TOML than in YAML, but the configs are shallow.

## Revisit when
Configs need a feature TOML lacks, such as anchors for shared blocks across many files, or an external tool requires YAML. Moving means a converter script and a new loader; the runs' JSON snapshots stay readable either way.
