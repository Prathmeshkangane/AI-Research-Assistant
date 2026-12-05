# Architecture

```mermaid
flowchart LR
    U[Browser / API client] --> F[Flask app<br/>routes: ask, search, research, api]
    F -->|login, history, library| M[(MySQL<br/>35,000 papers)]
    F --> S[search_service / rag_service]
    S -->|dense, filters| Q[(Qdrant<br/>papers_abstract, paper_chunks)]
    S -->|baseline + fallback| FA[(FAISS Flat index<br/>BGE-small 384-d)]
    S -->|keyword| B[BM25 over MySQL text]
    S --> G[Gemini 2.5 Flash]
    F --> A[LangGraph research agent]
    A --> S
    A --> G
    E[Offline tools] --> EM[embedding_service<br/>GPU, OOM back-off]
    EM --> FA
    EM -.sync.-> Q
    E --> ML[MLflow]
    E --> R[RAGAS + DeepEval<br/>Gemini as judge]
    F -.optional request logging.-> ML
```

## Components

| Concern | Module | Notes |
|---|---|---|
| Web + JSON API | `app.py`, `routes/*.py` | Existing routes unchanged; `routes/api.py` and `routes/research.py` added |
| Search | `services/search_service.py` | FAISS by default, Qdrant when selected, automatic fallback reported in the response |
| RAG | `services/rag_service.py` | `answer_question()` unchanged; `answer_question_detailed()` adds backend choice, contexts and timings |
| Vector store | `services/vector_store.py`, `qdrant_indexing.py`, `qdrant_retrieval.py` | Deterministic point ids (UUIDv5 from the arXiv id), so re-sync never duplicates |
| Embeddings | `services/embedding_service.py`, `index_manager.py` | Same text template and model as the first 10,000 papers; only missing papers are embedded |
| Integrity | `services/index_integrity.py`, `scripts/verify_index.py` | MySQL <-> FAISS <-> Qdrant checks |
| Agent | `services/research_agent.py` | LangGraph, dependency-injected LLM and retriever |
| Tracking | `services/experiment_tracking.py` | MLflow wrapper; no-op when disabled |
| Evaluation | `evaluation/*.py` | retrieval experiments, RAGAS / DeepEval harness, benchmark |

## Key decisions

- **FAISS stays.** It is the exact baseline, the fallback when Qdrant is down and the reference the Qdrant results are compared against.
- **Same vector space for old and new papers.** New vectors use the identical text template, model, normalisation and fp32 precision as the first 10,000.
- **No silent fallback while evaluating.** Evaluation configurations that name Qdrant raise instead of quietly using FAISS.
- **One gunicorn worker with threads.** The model and index are loaded per worker; the rate limiter is in-memory per worker.
