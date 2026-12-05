# MLflow guide

## What is tracked
| Experiment | Created by | One run per | Logged |
|---|---|---|---|
| `retrieval-embedding-models` | `retrieval_experiments.py embedding-models` | embedding model | model, dim, prefixes, corpus size, eval-set hash, git commit, Recall@1/3/5/10, Precision, MRR@10, NDCG@10, latency p50/p95/mean, per-query ranks |
| `retrieval-backends` | `... backends` | FAISS exact / Qdrant HNSW / Qdrant exact | same |
| `retrieval-strategies` | `... strategies` | dense / BM25 / hybrid RRF weights | same |
| `rag-retrieval-configs` | `rag_eval.py retrieval` | production retrieval configuration | same, through the real `rag_service` code paths |
| `rag-evaluation` | `rag_eval.py report` | configuration | retrieval + RAGAS + DeepEval means, report markdown |
| `system-benchmark` | `benchmark_system.py` | benchmark run | latencies, RSS memory, GPU info |
| `app-runtime` | Flask app, only if `MLFLOW_LOG_REQUESTS=1` | request | timings, source counts |

Metric names are stored as `recall_at_5`, `mrr_at_10`, `ndcg_at_10` because MLflow rejects `@`.

## Reproducibility
Every run records the SHA-256 of the evaluation set, the number of queries, the corpus size, the git commit and all configuration values. Re-running a command with the same inputs yields the same retrieval numbers (retrieval is deterministic; only latency varies).

## Dashboard
- Local: `mlflow ui --backend-store-uri sqlite:///mlflow.db --port 5001`
- Docker: `docker compose up -d mlflow` -> http://localhost:5001 (the compose file sets `--allowed-hosts`; without it MLflow 3 answers 403 to requests from other containers).
- MLflow 3 no longer supports plain `file:` stores; use SQLite or a server.

Compare models: open an experiment, tick several runs, press **Compare**, choose the parallel-coordinates or scatter view with `recall_at_5` and `latency_ms.p50`.

## Screenshots for the portfolio (capture yourself after running Phase 2/3)
Real screenshots cannot be generated without your data. Capture and save into `docs/images/`:
1. `mlflow_experiments.png` - experiment list
2. `mlflow_embedding_comparison.png` - Compare view of the embedding-model runs
3. `mlflow_backends.png` - FAISS vs Qdrant runs
4. `mlflow_run_detail.png` - one run's parameters and metrics
