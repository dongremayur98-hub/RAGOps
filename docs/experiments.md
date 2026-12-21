# Experiments

Written by `scripts/experiment_report.py` from `eval/runs/*/summary.json`. Compare runs
only within one table, and check a difference with `scripts/compare_runs.py` before
believing it: with this many questions, a few points is often noise.

## Dataset e814643b7a3c…, split dev, 16 indexed documents

| run | setup | mode | items | hit@5 | MRR | recall@5 | ctx precision | faithfulness | correctness | p50 s | p95 s | $/question |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| baseline-vector | vector, sentence-512-64 | retrieval | 12 | 0.833 | 0.598 | 0.792 | - | - | - | 0.007 | 0.228 | - |
| bm25 | bm25, sentence-512-64 | retrieval | 12 | 0.833 | 0.715 | 0.792 | - | - | - | 0.401 | 0.624 | - |
| hybrid-relative-0.3 | hybrid_relative, alpha 0.3, sentence-512-64 | retrieval | 12 | 0.917 | 0.739 | 0.875 | - | - | - | 0.342 | 0.451 | - |
| hybrid-relative-0.5 | hybrid_relative, alpha 0.5, sentence-512-64 | retrieval | 12 | 0.917 | 0.765 | 0.875 | - | - | - | 0.339 | 0.473 | - |
| hybrid-relative-0.7 | hybrid_relative, alpha 0.7, sentence-512-64 | retrieval | 12 | 0.917 | 0.718 | 0.875 | - | - | - | 0.344 | 0.459 | - |
| hybrid-rrf | hybrid_rrf, sentence-512-64 | retrieval | 12 | 1.000 | 0.711 | 0.917 | - | - | - | 0.346 | 0.453 | - |
| baseline-judged (incomplete) | vector, sentence-512-64 | judged | 4 | 1.000 | 0.467 | 1.000 | 0.167 | 1.000 | 1.000 | 83.985 | 210.968 | 0.00696 |
| chunk-1024-128 | vector, sentence-1024-128 | retrieval | 12 | 0.833 | 0.697 | 0.750 | - | - | - | 0.009 | 0.199 | - |
| pgvector-parity | vector, sentence-512-64 | retrieval | 12 | 0.833 | 0.598 | 0.792 | - | - | - | 0.010 | 0.025 | - |
| pgvector-keyword | bm25, sentence-512-64 | retrieval | 12 | 0.917 | 0.561 | 0.833 | - | - | - | 0.018 | 0.084 | - |
| pgvector-hybrid-rrf | hybrid_rrf, sentence-512-64 | retrieval | 12 | 1.000 | 0.743 | 0.917 | - | - | - | 0.032 | 0.083 | - |

## Dataset e814643b7a3c…, split test, 16 indexed documents

| run | setup | mode | items | hit@5 | MRR | recall@5 | ctx precision | faithfulness | correctness | p50 s | p95 s | $/question |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| baseline-vector-test | vector, sentence-512-64 | retrieval | 6 | 0.833 | 0.625 | 0.833 | - | - | - | 0.007 | 0.232 | - |
| bm25-test | bm25, sentence-512-64 | retrieval | 6 | 1.000 | 0.694 | 0.917 | - | - | - | 0.334 | 0.472 | - |
| hybrid-relative-0.3-test | hybrid_relative, alpha 0.3, sentence-512-64 | retrieval | 6 | 1.000 | 0.722 | 0.917 | - | - | - | 0.340 | 0.464 | - |
| hybrid-relative-0.5-test | hybrid_relative, alpha 0.5, sentence-512-64 | retrieval | 6 | 0.833 | 0.767 | 0.833 | - | - | - | 0.342 | 0.462 | - |
| hybrid-relative-0.7-test | hybrid_relative, alpha 0.7, sentence-512-64 | retrieval | 6 | 0.833 | 0.833 | 0.833 | - | - | - | 0.339 | 0.454 | - |
| hybrid-rrf-test | hybrid_rrf, sentence-512-64 | retrieval | 6 | 1.000 | 0.783 | 0.917 | - | - | - | 0.341 | 0.454 | - |
