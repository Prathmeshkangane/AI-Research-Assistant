# Performance benchmarks

**Status: not measured on your machine yet.** Run:
```
python evaluation/benchmark_system.py
```
It writes `evaluation/results/benchmark.json` and an MLflow run in `system-benchmark`. Paste the values here; nothing in this repository is estimated.

| Measurement | Where it comes from |
|---|---|
| Query encoding latency | `encode_ms` |
| FAISS exact search | `faiss_search_ms` |
| Qdrant HNSW / exact search | `qdrant_hnsw_search_ms`, `qdrant_exact_search_ms` |
| End-to-end retrieval (encode + search + MySQL) | `end_to_end_*_ms` |
| Process memory | `rss_mb` (before imports, after model + FAISS load, after benchmark) |
| GPU | `gpu`, `gpu_idle_before`, `gpu_during_encode` (nvidia-smi) |
| Embedding throughput for the 25,000 new papers | printed per shard by `build_embeddings_25k.py` (papers/s) |

## Things measured while developing (synthetic data, CPU sandbox, real Qdrant 1.15.5 server)
These show behaviour, not your hardware's speed:
- 35,000 synthetic 384-d points indexed in about 10 s; a second identical sync left exactly 35,000 points (no duplicates).
- `points_count` from the collection info is approximate right after upserts (it reported 54,640-55,152 for 35,000 real points); the exact `count` is what the integrity checks use.
- HNSW is approximate: 6 of 35,000 random vectors were not their own top-1 hit, so the sweep accepts top-5 and the strict check uses exact search.
