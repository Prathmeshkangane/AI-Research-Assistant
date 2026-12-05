# Interview preparation

## 60-second explanation
"I started with a Flask RAG app over 10,000 arXiv papers and grew it to 35,000. Dense retrieval uses BGE-small embeddings; I added Qdrant for filtered search but kept the original FAISS index as an exact baseline and automatic fallback. Answers come from Gemini and cite their sources. On top of that I built a LangGraph agent that plans searches, retrieves, analyses papers, verifies each claim against the abstract, finds research gaps and writes a cited report. I measure everything: MLflow tracks retrieval experiments, and RAGAS plus DeepEval score faithfulness and relevancy."

## Design questions
**Why keep FAISS?** Exact search is the ground truth for recall, the fallback when Qdrant is down, and the baseline that shows what Qdrant adds (filters, persistence, HNSW speed).
**Why hybrid retrieval?** Dense models miss exact terms (acronyms, method names); BM25 misses paraphrases. RRF fuses ranks without calibrating scores.
**How do you avoid re-embedding?** Ids in MySQL minus ids in the FAISS index = the missing set. Vectors use the same text template, model and fp32 precision, so old and new vectors share one space. Shards are checkpointed so a crash costs nothing.
**How do you prevent duplicates in Qdrant?** Point ids are UUIDv5 of the arXiv id, so upserting twice overwrites. Verified: re-sync left exactly 35,000 points.
**Why a graph instead of a prompt?** Separate nodes can fail, be tested and be retried independently. One node failing degrades the report instead of crashing; verification and citation checks are explicit steps.
**How do you know the agent does not hallucinate citations?** The `cite` node removes any `[n]` outside the retrieved range and the response reports what it removed; gaps and comparison rows that reference unknown papers are dropped.
**Evaluation pitfalls?** LLM judges are noisy and biased towards their own model; context precision/recall need a reference (I use the gold abstract as a proxy); the 141 queries predate 25,000 papers; sample sizes are small, so I report how many samples each metric was computed on and use NaN, never 0, for failures.

## Real problems I hit (good stories)
- **Qdrant `points_count` is approximate** after upserts (54,640 reported for 35,000 points). Integrity checks use exact `count`.
- **HNSW is approximate:** 6 of 35,000 vectors were not their own top-1 hit, so the strict check uses exact search and the full sweep accepts top-5.
- **MLflow 3** dropped plain file stores, rejects `@` in metric names (`Recall@5` becomes `recall_at_5`) and returns 403 for unknown Host headers, which breaks container-to-container logging unless `--allowed-hosts` is set.
- **RAGAS/DeepEval APIs move quickly:** versions are pinned and the wiring is tested with scripted judges.
- **Gunicorn's 30 s timeout** would kill the agent (about 7 LLM calls); the container uses 300 s and one worker.

## Likely follow-ups
Scaling beyond 35k (HNSW parameters, quantisation, sharding), re-ranking with a cross-encoder (an earlier `eval_rerank.py` exists in the repo), full-text vs abstract grounding, caching LLM calls, evaluating with human-written references, multi-user rate limiting with Redis instead of in-memory counters.
