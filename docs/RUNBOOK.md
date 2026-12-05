# Runbook: bringing the project to 35,000 searchable papers

Windows CMD, from the project root (next to `app.py`), virtual environment active.
Every step is safe to re-run. Steps marked **GPU** use your RTX 3050 automatically when CUDA PyTorch is installed.

## 0. One-time setup
```
pip install -r requirements-eval.txt
python -c "import torch; print(torch.cuda.is_available())"
```
If that prints `False`, install the CUDA build of PyTorch from pytorch.org for your CUDA version, then check again.
Start Qdrant (`docker compose up -d qdrant` or your existing container) and copy `.env.example` to `.env`.

## 1. Phase 1: embed only the missing 25,000 papers  **GPU**
```
python scripts/build_embeddings_25k.py --dry-run
python scripts/build_embeddings_25k.py --device auto --batch-size 64
```
- Embeds only papers that are in MySQL but not in `embeddings/papers.index`. The 10,000 existing vectors are untouched.
- Shards are checkpointed in `embeddings/_pending/`; if it stops, run the same command again.
- `embeddings/backup-<timestamp>/` keeps the previous index.
- On an out-of-memory error the batch size is halved automatically. Add `--fp16` for speed (vectors differ by ~1e-3 from the fp32 ones already stored, so it is off by default).

Then sync Qdrant (idempotent, no duplicates) and verify:
```
python scripts/qdrant_sync.py --papers --verify
python scripts/verify_index.py --expected 35000 --json evaluation/results/index_verification.json
```
Restart the Flask app afterwards so it loads the bigger FAISS index.
`verify_index.py --full-search` additionally sweeps all 35,000 papers (slow, ~6 ms each).

## 2. Phase 2: experiments in MLflow
```
python evaluation/retrieval_experiments.py backends
python evaluation/retrieval_experiments.py strategies
python evaluation/retrieval_experiments.py embedding-models --models BAAI/bge-small-en-v1.5,sentence-transformers/all-MiniLM-L6-v2
mlflow ui --backend-store-uri sqlite:///mlflow.db --port 5001
```
Open http://localhost:5001. Other embedding models are embedded once for the whole corpus and cached in `embeddings_experiments/`.

## 3. Phase 3: RAG evaluation
```
python evaluation/rag_eval.py retrieval
python evaluation/rag_eval.py generate --n 30 --configs hybrid-faiss,hybrid-qdrant
python evaluation/rag_eval.py judge --frameworks ragas,deepeval
python evaluation/rag_eval.py report
```
`generate` and `judge` stop cleanly when the Gemini quota is reached and continue where they stopped on the next run.
The report is written to `evaluation/results/rag_evaluation_report.md`; copy it over `docs/RAG_EVALUATION_REPORT.md`.

## 4. Phase 6: tests and benchmark
```
python -m pytest -q
set "QDRANT_TEST_URL=http://localhost:6333"
python -m pytest -q tests/test_qdrant_server_integration.py
python evaluation/benchmark_system.py
```

## 5. Phase 7: Docker
```
docker compose up -d --build
python scripts/smoke_test_stack.py --mlflow http://localhost:5001 --qdrant http://localhost:6333
```
Restoring your data into the compose MySQL:
```
mysqldump -u root -p research_assistant > dump.sql
docker compose exec -T db sh -c "mysql -uroot -p$MYSQL_ROOT_PASSWORD research_assistant" < dump.sql
```
`./embeddings` is mounted read-only into the web container.

## Suggested `.env` for the final demo
`RAG_VECTOR_BACKEND=qdrant` once `verify_index.py` passes. FAISS then remains the automatic fallback.
