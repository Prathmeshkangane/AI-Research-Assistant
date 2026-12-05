# How to apply this update

This zip is an **overlay**: unzip it on top of your project root (the folder that contains `app.py`). Folders are real this time.
Your uploaded zip was flattened, so I inferred each file's folder from its imports and header comments. Check the "REPLACES" list against your tree before overwriting (use git diff).

## REPLACES existing files (complete updated files)
| File | What changed |
|---|---|
| `services/rag_service.py` | `dense_retrieve` / `hybrid_retrieve` accept `backend`, `min_similarity`, `allow_fallback`; new `answer_question_detailed()` + `RagResult`; `answer_question()` behaves exactly as before |
| `services/qdrant_retrieval.py` | adds public `in_cooldown()` |
| `app.py` | registers `api_bp` and `research_bp` |
| `routes/search.py` | search goes through `services/search_service.py` (same results on the default FAISS backend) |
| `templates/base.html` | "Research" nav link; footer text 35,000 |
| `templates/login.html` | text says 35,000 papers |
| `tests/conftest.py` | fake modules get a `__spec__` (needed once RAGAS/`datasets` is importable) |
| `scripts/build_embeddings_25k.py` | was an empty file; now the incremental GPU embedder |
| `requirements.txt` | adds `langgraph`, `psutil` |
| `.gitignore` | MLflow / embedding work files |
| `README.md` | full README (was only the CI badge) |

**Check before overwriting:** `Dockerfile`, `docker-compose.yml`, `.dockerignore` were not in your zip. If you already have them, diff first.
**Not included on purpose:** `models/__init__.py` (it was missing from the flattened zip; it must contain `db = SQLAlchemy()`), and the empty `__init__.py` files.

## NEW files
`services/`: embedding_service, index_manager, index_integrity, experiment_tracking, search_service, research_agent
`routes/`: api, research · `templates/research.html`
`scripts/`: verify_index, smoke_test_stack
`evaluation/`: retrieval_experiments, rag_eval, rag_metrics, judges, benchmark_system
`tests/`: test_phase1 ... test_phase6
`docs/`: ARCHITECTURE, API, LANGGRAPH_WORKFLOW, RUNBOOK, MLFLOW_GUIDE, RAG_EVALUATION_REPORT, PERFORMANCE_BENCHMARKS, PORTFOLIO, INTERVIEW_PREP
root: `Dockerfile`, `docker-compose.yml`, `.dockerignore`, `.env.example`, `requirements-eval.txt`, `requirements-dev.txt`

## Next
```
pip install -r requirements-eval.txt
python -m pytest -q
```
Then follow `docs/RUNBOOK.md` (embed the missing 25,000 papers on the GPU, sync Qdrant, verify, run experiments and evaluation).
