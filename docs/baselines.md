# Baselines

The Phase 1 baseline: how well the basic pipeline (vector search, then one grounded answer
call) does on the frozen `golden_v0` set, with the whole corpus indexed. Every later change
to quality is compared with these numbers, or with a later baseline that replaces them.

Compare a new run with these only when its dataset, its indexed documents and its
collection match. Each run's `summary.json` lists all three.

## Phase 1 baseline (2026-12-17)

**Setup shared by both runs**

| Setting | Value |
|---|---|
| Dataset | `eval/datasets/golden_v0.jsonl` (22 items: 18 answerable, 4 unanswerable), sha256 `f6df194b…b48d42` |
| Indexed documents | all 16 corpus PDFs (hr 6, legal 5, finance 5), 1,661 chunks |
| Collection | `chunks__gemini-embedding-2__768__sentence-512-64` (Chroma) |
| Embedding | `gemini-embedding-2`, 768 dimensions |
| Chunking | sentence splitter, 512 tokens, 64 overlap, never across a page |
| Retrieval | `vector` (cosine similarity); no reranking, query rewriting or context expansion |

### Retrieval: `eval/runs/20261217T083722Z-retrieval`

Made by `scripts/eval_retrieval.py --dataset eval/datasets/golden_v0.jsonl` (top 10 chunks
per question). A retrieved chunk is relevant when it is from an evidence file and page and
holds at least half of that evidence quote's words (`evaluation/relevance.py`, M2.2), so the
numbers do not depend on chunk size. Recall counts evidence items, not pages.

| Type | Items | Hit@1 | Hit@3 | Hit@5 | Hit@10 | Recall@5 | Recall@10 | MRR |
|---|---|---|---|---|---|---|---|---|
| **all** | 18 | 0.444 | 0.722 | **0.833** | 0.944 | 0.806 | 0.889 | **0.607** |
| factoid | 6 | 0.333 | 0.667 | 0.833 | 1.000 | 0.833 | 1.000 | 0.529 |
| numeric | 4 | 0.500 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 0.708 |
| table | 4 | 0.500 | 0.750 | 1.000 | 1.000 | 1.000 | 1.000 | 0.688 |
| multi-page | 2 | 0.500 | 0.500 | 0.500 | 1.000 | 0.500 | 0.750 | 0.583 |
| multi-document | 2 | 0.500 | 0.500 | 0.500 | 0.500 | 0.250 | 0.250 | 0.500 |

How to read it:

- **Hit@k**: the share of questions with at least one relevant chunk in the top k.
- **Recall@k**: the share of each question's evidence found in the top k, averaged.
- **MRR** (mean reciprocal rank): 1 divided by the rank of the first relevant chunk,
  averaged. 1.0 means the best chunk always comes first.

Questions that miss at rank 5:

| Item | Type | What happened |
|---|---|---|
| hr-007 | multi-document | no evidence in the top 10 |
| legal-002 | factoid | first relevant chunk at rank 7 |
| legal-004 | multi-page | first relevant chunk at rank 6; half its evidence in the top 10 |
| legal-005 | multi-document | first chunk at rank 1, but only one of its two documents found |

Questions whose evidence is spread across documents are the weakest: a single query vector
tends to find one document. The Phase 3 experiments (hybrid search, reranking, multi-query)
are measured against this.

Latency: p50 2.00 s, p95 2.10 s per question, almost all of it the query embedding call
(the Chroma search itself has a p50 of 0.013 s).

### Answers: `eval/runs/20261217T083804Z-answers`

Made by `scripts/eval_answers.py --dataset eval/datasets/golden_v0.jsonl`: the top 6 chunks
go to `gemini-3.5-flash-lite` with prompt `answer-v1`; abstention threshold 0.55.

| Metric | Value | Phase 1 acceptance |
|---|---|---|
| Citation validity | **1.0** | must be 1.0 ✅ |
| Answers with citation problems | 0 | — |
| Unanswerable questions abstained | **1.0** (4 of 4) | at least 0.667 ✅ |
| Answerable questions answered | 1.0 (18 of 18) | — |
| Context precision | 0.204 | — |
| Context recall | 0.833 | — |

All 4 abstentions came from the model finding no answer in the sources
(`model_found_no_answer`), not from the similarity threshold.

Context precision is low because most of the 6 chunks sent to the model are not evidence:
a factoid question usually has one evidence page. That costs tokens, not correctness.

### Abstention threshold

The threshold (`min_similarity_to_answer`, 0.55) skips the answer call when the best chunk's
similarity is below it. On this run it never fired:

| Questions | Best-chunk similarity |
|---|---|
| answerable (18) | 0.731 to 0.854 |
| unanswerable (4) | 0.587, 0.649, 0.718, 0.741 |

The two ranges overlap (0.741 > 0.731), so no threshold separates them. 0.72 would catch 3 of
the 4 unanswerable questions without losing an answerable one, but by a margin of 0.013 on
22 questions. The threshold stays at 0.55, and the model's own abstention does the work.
Recalibrate it on the `dev` split of `golden_v1` (Phase 2), which has more unanswerable
items.

### Running it again

The question embeddings are now cached, so re-running both scripts costs no embedding
quota: only up to 22 answer calls. Notes from this run: the answer script stopped once on a
Gemini `503 UNAVAILABLE` ("high demand") after its retries, and was re-run; it does not
resume, so a re-run repeats the calls already made. `scripts/run_eval.py` (M2.5) resumes.
