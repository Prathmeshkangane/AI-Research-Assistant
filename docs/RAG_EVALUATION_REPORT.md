# RAG evaluation report

**Status: not run yet.** This file intentionally contains no numbers. The numbers must come from your run:

```
python evaluation/rag_eval.py retrieval
python evaluation/rag_eval.py generate --n 30
python evaluation/rag_eval.py judge
python evaluation/rag_eval.py report
```
then replace this file with `evaluation/results/rag_evaluation_report.md` (generated, with real values and sample counts).

## What the report will contain
- **Retrieval, all 141 queries, no LLM:** Recall@1/3/5/10, MRR@10, NDCG@10, p50/p95 latency for `faiss-dense`, `qdrant-dense`, `bm25`, `hybrid-faiss`, `hybrid-qdrant`, plus a per-query-style breakdown.
- **Generation, sampled queries:** share of real answers vs refusals, whether the gold paper was among the sources, retrieval and LLM latency.
- **RAGAS and DeepEval:** faithfulness, answer relevancy, context precision, context recall per configuration, each with the number of samples where the metric could be computed.

## Method and honest limits
- Retrieval metrics are exact: every query has one gold paper (`evaluation/eval_set.json`).
- LLM-judged metrics use Gemini (`GEMINI_JUDGE_MODEL`, default the generator model). A model grading its own output is biased; use a different judge model if available. Judges are noisy: ignore differences of a few points on 30 samples.
- Context precision/recall use the gold paper's abstract as the reference answer (a proxy).
- The 141 queries were written for the first 10,000 papers. In a 35,000-paper index they are a harder retrieval test but do not cover the 25,000 newer papers. To extend it, `python evaluation/eval_retrieval.py gen --n 100` writes queries (with Gemini) for papers that are not yet in the eval set and appends them; the harness then picks them up.
- The harness itself is tested (`tests/test_phase3_rag_eval.py`) with scripted judges, which proves the wiring and the NaN handling, not the quality of Gemini's grading.
