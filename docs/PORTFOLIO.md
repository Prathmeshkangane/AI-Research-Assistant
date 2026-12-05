# Portfolio description

## One-paragraph summary
A production-oriented research assistant over 35,000 arXiv papers. It combines BGE dense retrieval and BM25 with Reciprocal Rank Fusion over Qdrant (with an exact FAISS baseline as fallback), generates cited answers with Gemini, and runs a LangGraph agent that plans searches, verifies every extracted claim against the source abstract, identifies research gaps and writes a cited report. Retrieval and generation quality are measured reproducibly with MLflow, RAGAS and DeepEval, and the whole system runs from one Docker Compose file.

## Resume bullets (fill the brackets with YOUR measured values)
- Built a hybrid RAG platform (BGE + BM25 + RRF, Qdrant/FAISS, Gemini) over 35,000 arXiv papers; Recall@10 of [x] and MRR@10 of [y] on a 141-query evaluation set (`rag_eval.py retrieval`).
- Implemented a 9-node LangGraph research agent with claim verification against abstracts and citation validation; [z]% of extracted claims survived verification in my evaluation.
- Created an MLflow-tracked experiment workflow comparing embedding models and vector backends (Recall@K, MRR, NDCG, p95 latency) with dataset hashes and git commits for reproducibility.
- Wrote an evaluation harness using RAGAS and DeepEval with a Gemini judge, quota-aware and resumable; faithfulness [a], answer relevancy [b].
- Engineered GPU-accelerated incremental embedding (CUDA, OOM back-off, checkpointed shards) that embeds only missing documents and keeps FAISS and Qdrant consistent; verified with MySQL<->FAISS<->Qdrant integrity checks.
- 264 automated tests (plus 6 that run against a real Qdrant server); found and handled real-world pitfalls (approximate Qdrant counts, HNSW recall, MLflow 3 host checks).

## Demo script (5 minutes)
1. `/api/status` - 35,000 in MySQL, FAISS and Qdrant. 2. `/search` with a year/category filter on Qdrant. 3. `/ask` with citations. 4. `/research` on an open-problem question; show the trace, verification rate and gaps. 5. MLflow comparison of FAISS vs Qdrant vs BM25 vs hybrid.
