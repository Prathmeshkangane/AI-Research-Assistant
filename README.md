# AI Research Assistant

![CI](https://github.com/Prathmeshkangane/AI-Research-Assistant/actions/workflows/ci.yml/badge.svg)

Search, question-answering and multi-step literature review over **35,000 arXiv papers**, built as an end-to-end RAG system: BGE embeddings, Qdrant with a FAISS baseline/fallback, Gemini generation, a LangGraph research agent, MLflow experiment tracking and RAGAS + DeepEval evaluation, served by Flask and deployable with Docker Compose.

> Status honesty: everything below is implemented and covered by an automated test-suite. Numbers that depend on your data, GPU or Gemini quota (retrieval metrics, RAGAS/DeepEval scores, latency) are **produced by the commands in [docs/RUNBOOK.md](docs/RUNBOOK.md)** and are not hard-coded anywhere in this repository.

## Features
| | |
|---|---|
| Semantic search | BGE-small-en-v1.5 (384-d, normalised) over FAISS (exact baseline) or Qdrant (HNSW, year/category filters); automatic FAISS fallback |
| Hybrid retrieval | dense + BM25 fused with Reciprocal Rank Fusion |
| RAG answers | Gemini 2.5 Flash, grounded in retrieved abstracts or PDF passages, every claim cited `[n]` |
| Research agent | LangGraph: understand, plan, retrieve, analyse, **verify**, find gaps, compare, report, validate citations ([workflow](docs/LANGGRAPH_WORKFLOW.md)) |
| Experiment tracking | MLflow: embedding models, backends, retrieval strategies, Recall@K / MRR / NDCG / latency ([guide](docs/MLFLOW_GUIDE.md)) |
| RAG evaluation | RAGAS and DeepEval (faithfulness, answer relevancy, context precision/recall) plus exact retrieval metrics on a 141-query set |
| GPU embedding | CUDA when available, automatic batch back-off on out-of-memory, resumable, only missing papers are embedded |
| Integrity checks | MySQL <-> FAISS <-> Qdrant: counts, unique ids, dimensions, duplicates, metadata, searchability |
| JSON API | `/api/search`, `/api/ask`, `/api/research`, `/api/compare`, `/api/status` ([docs](docs/API.md)) |

Architecture: [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md).

## Quick start (Windows, local)
```
python -m venv venv
venv\Scripts\activate
pip install -r requirements-eval.txt
copy .env.example .env          (set SECRET_KEY, DB_PASSWORD, GEMINI_API_KEY)
python app.py
```
Requires MySQL with the `research_assistant` database and the `embeddings/` folder (`papers.index`, `paper_ids.pkl`, `meta.json`). Qdrant is optional: `RAG_VECTOR_BACKEND=faiss` (default) never contacts it.

Bring the data to 35,000 papers and index it: follow [docs/RUNBOOK.md](docs/RUNBOOK.md).

## Docker
```
copy .env.example .env
docker compose up -d --build
python scripts/smoke_test_stack.py --mlflow http://localhost:5001 --qdrant http://localhost:6333
```
Services: `web` (:5000), `db` (MySQL), `qdrant` (:6333), `mlflow` (:5001). See the runbook for restoring your data.

## Configuration
All settings are environment variables; see [.env.example](.env.example). Secrets live only in `.env` (git-ignored).

## Tests
```
python -m pytest -q
```
The suite uses fakes for the embedding model, FAISS and Gemini, an in-memory Qdrant, a real MLflow SQLite store, real LangGraph, real RAGAS and DeepEval with scripted judges, and a real HTTP server for the smoke test. Six extra tests run against a real Qdrant server when `QDRANT_TEST_URL` is set.

## Project layout
```
app.py  config.py  extensions.py
routes/       auth, search, ask, research, api, history, saved, compare, summarize
services/     rag_service, search_service, research_agent, vector_store, qdrant_*, embedding_service,
              index_manager, index_integrity, experiment_tracking, llm, semantic_search, fulltext_service ...
scripts/      build_embeddings_25k, qdrant_sync, verify_index, smoke_test_stack, import/export tools
evaluation/   retrieval_experiments, rag_eval, rag_metrics, judges, benchmark_system, eval_set.json ...
tests/        unit + integration tests
docs/         architecture, API, workflow, runbook, MLflow guide, evaluation + benchmark reports
```

## Known limitations
- The research agent reads abstracts, not full text; claim verification is LLM-based.
- Gemini free-tier quotas limit how many evaluation samples one session can judge; the harness resumes.
- The 141 evaluation queries predate the 25,000 newer papers.
- The Docker setup has not been executed in the environment where it was written; use the smoke test to verify it on your machine.
