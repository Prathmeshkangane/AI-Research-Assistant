"""
Performance benchmark: search latency, memory and GPU (Phase 6).

Measures, on YOUR machine, and writes evaluation/results/benchmark.json
(+ MLflow experiment "system-benchmark" unless --no-mlflow):

  * query encoding latency (BGE-small on cpu and, when available, cuda)
  * FAISS exact search latency (search only)
  * Qdrant HNSW and exact search latency (search only)
  * end-to-end dense / hybrid retrieval latency (encode + search + MySQL fetch)
  * process memory (RSS) before and after loading the model/index
  * GPU memory / utilisation (torch + nvidia-smi) while encoding

    python evaluation/benchmark_system.py
    python evaluation/benchmark_system.py --queries 100 --warmup 10

Nothing is estimated: every number in the output was measured by this run.
"""

import argparse
import json
import os
import subprocess
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, ".."))
sys.path.insert(0, ROOT)
sys.path.insert(0, HERE)

import retrieval_metrics as rm


def rss_mb():
    import psutil

    return round(psutil.Process(os.getpid()).memory_info().rss / 1024 ** 2, 1)


def nvidia_smi():
    """GPU utilisation / memory from nvidia-smi, or None when unavailable."""

    try:
        out = subprocess.run(
            ["nvidia-smi", "--query-gpu=name,utilization.gpu,memory.used,memory.total",
             "--format=csv,noheader,nounits"],
            capture_output=True, text=True, timeout=10,
        )
        if out.returncode != 0 or not out.stdout.strip():
            return None
        name, util, used, total = [x.strip() for x in out.stdout.strip().splitlines()[0].split(",")]
        return {"name": name, "utilization_pct": float(util),
                "memory_used_mb": float(used), "memory_total_mb": float(total)}
    except Exception:
        return None


def timed(fn, items, warmup=5):
    """Latency list (ms) of ``fn(item)`` after ``warmup`` untimed calls."""

    for item in items[:warmup]:
        fn(item)

    out = []

    for item in items:
        t0 = time.perf_counter()
        fn(item)
        out.append((time.perf_counter() - t0) * 1000)

    return out


def summary(latencies):
    s = rm.latency_summary(latencies)
    return {k: round(v, 2) for k, v in s.items()}


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--eval-set", default=os.path.join(HERE, "eval_set.json"))
    parser.add_argument("--queries", type=int, default=100)
    parser.add_argument("--warmup", type=int, default=5)
    parser.add_argument("--no-mlflow", action="store_true")
    args = parser.parse_args()

    report = {"rss_mb": {"before_imports": rss_mb()}}

    queries = [r["query"] for r in json.load(open(args.eval_set, encoding="utf-8"))][:args.queries]

    from app import app
    from services import embedding_service as es
    from services import rag_service as rag
    from services import semantic_search as ss
    from services import vector_store as vs

    report["rss_mb"]["after_model_and_faiss_load"] = rss_mb()
    report["gpu"] = es.gpu_info()
    report["environment"] = {"queries": len(queries), "faiss_vectors": int(ss.index.ntotal),
                             "embedding_model": ss.EMBED_MODEL,
                             "encoder_device": str(getattr(ss.model, "device", "unknown"))}

    gpu_before = nvidia_smi()

    report["encode_ms"] = summary(timed(lambda q: ss.encode_query(q), queries, args.warmup))
    report["gpu_during_encode"] = nvidia_smi()
    report["gpu_idle_before"] = gpu_before

    vectors = [ss.encode_query(q) for q in queries]

    def faiss_search(v):
        ss.index.search(v, 10)

    report["faiss_search_ms"] = summary(timed(faiss_search, vectors, args.warmup))

    store = vs.get_store()
    health = store.health()

    if health["available"]:
        collection = store.settings.papers_collection
        report["qdrant_points"] = store.count(collection)
        report["qdrant_hnsw_search_ms"] = summary(
            timed(lambda v: store.search(collection, v[0], top_k=10), vectors, args.warmup))
        report["qdrant_exact_search_ms"] = summary(
            timed(lambda v: store.search(collection, v[0], top_k=10, exact=True), vectors, args.warmup))
    else:
        report["qdrant"] = f"not measured: {health['error']}"

    with app.app_context():
        report["end_to_end_dense_faiss_ms"] = summary(timed(
            lambda q: rag.dense_retrieve(q, top_k=10, backend="faiss", min_similarity=0.0), queries, args.warmup))
        report["end_to_end_hybrid_faiss_ms"] = summary(timed(
            lambda q: rag.hybrid_retrieve(q, top_k=10, backend="faiss"), queries, args.warmup))

        if health["available"]:
            report["end_to_end_dense_qdrant_ms"] = summary(timed(
                lambda q: rag.dense_retrieve(q, top_k=10, backend="qdrant", min_similarity=0.0), queries, args.warmup))
            report["end_to_end_hybrid_qdrant_ms"] = summary(timed(
                lambda q: rag.hybrid_retrieve(q, top_k=10, backend="qdrant"), queries, args.warmup))

    report["rss_mb"]["after_benchmark"] = rss_mb()
    report["measured_at"] = time.strftime("%Y-%m-%d %H:%M:%S")

    out = os.path.join(HERE, "results", "benchmark.json")
    os.makedirs(os.path.dirname(out), exist_ok=True)

    with open(out, "w", encoding="utf-8") as handle:
        json.dump(report, handle, indent=2)

    print(json.dumps(report, indent=2))
    print(f"saved {out}")

    if not args.no_mlflow:
        from services import experiment_tracking as et

        flat = {}
        for key, value in report.items():
            if isinstance(value, dict) and "p50" in value:
                flat.update({f"{key}.{k}": v for k, v in value.items()})
        flat.update({f"rss_mb.{k}": v for k, v in report["rss_mb"].items()})

        with et.start_run("system-benchmark", "benchmark") as run:
            run.params(report["environment"])
            run.metrics(flat)
            run.dict(report, "benchmark.json")


if __name__ == "__main__":
    main()
