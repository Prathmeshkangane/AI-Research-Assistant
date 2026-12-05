"""
Reproducible retrieval experiments, tracked in MLflow (Phase 2).

Experiments (each configuration = one MLflow run):

  embedding-models   dense retrieval with several embedding models
                     (BGE-small is the project's model; others are comparisons)
  backends           FAISS exact vs Qdrant HNSW vs Qdrant exact (BGE-small)
  strategies         dense vs BM25 vs hybrid RRF (BGE-small), incl. RRF weights

Every run logs: model / backend / strategy parameters, corpus size, eval-set
hash, git commit, Recall@K, Precision@K, MRR@10, NDCG@10, search latency
(p50/p95/mean), plus the per-query rank table as an artifact.

Run from the project root, Windows CMD:

    python evaluation/retrieval_experiments.py backends
    python evaluation/retrieval_experiments.py strategies
    python evaluation/retrieval_experiments.py embedding-models --models BAAI/bge-small-en-v1.5,sentence-transformers/all-MiniLM-L6-v2
    python evaluation/retrieval_experiments.py all
    mlflow ui --backend-store-uri sqlite:///mlflow.db --port 5001

Flags: --no-mlflow (only write evaluation/results/*.json), --limit N queries,
--device auto|cuda|cpu.  Embeddings for models other than the project's are
computed ONCE and cached in embeddings_experiments/<model>/ .

The pure functions at the top (no I/O, no model) are unit-tested.
"""

import argparse
import json
import os
import re
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, ".."))
RESULTS_DIR = os.path.join(HERE, "results")

sys.path.insert(0, ROOT)
sys.path.insert(0, HERE)

import numpy as np

import retrieval_metrics as rm

DEFAULT_KS = (1, 3, 5, 10)
RRF_K = 60

# Models whose query/document prefixes are known.  Unknown models run with no
# prefixes (stated in the run's parameters, so results stay interpretable).
KNOWN_MODELS = {
    "BAAI/bge-small-en-v1.5": {
        "query_prefix": "Represent this sentence for searching relevant passages:",
        "doc_prefix": "",
    },
    "BAAI/bge-base-en-v1.5": {
        "query_prefix": "Represent this sentence for searching relevant passages:",
        "doc_prefix": "",
    },
    "sentence-transformers/all-MiniLM-L6-v2": {"query_prefix": "", "doc_prefix": ""},
    "intfloat/e5-small-v2": {"query_prefix": "query:", "doc_prefix": "passage:"},
}


# --------------------------------------------------
# Pure helpers (unit-tested)
# --------------------------------------------------

def slug(name):
    return re.sub(r"[^A-Za-z0-9]+", "-", name).strip("-").lower()


def top_k_ids(matrix, ids, query_vector, depth):
    """Exact cosine/inner-product top-k over L2-normalised ``matrix``."""

    scores = matrix @ query_vector
    depth = min(depth, len(ids))
    part = np.argpartition(-scores, depth - 1)[:depth]
    order = part[np.argsort(-scores[part])]

    return [ids[i] for i in order]


def rrf_fuse(rank_lists, weights=None, k=RRF_K, depth=50):
    """Same formula as services.rag_service.rrf (kept separate: no app import)."""

    weights = weights or [1.0] * len(rank_lists)
    scores = {}

    for weight, ranking in zip(weights, rank_lists):
        for rank, pid in enumerate(ranking[:depth], start=1):
            scores[pid] = scores.get(pid, 0.0) + weight / (k + rank)

    return sorted(scores, key=scores.get, reverse=True)


def evaluate_search(queries, gold, search_fn, ks=DEFAULT_KS, depth=50):
    """
    ``search_fn(query_item, depth) -> [paper ids]``.  Times every call.

    Returns (metrics dict, per-query rankings, latency list in ms).
    """

    rankings, latencies = [], []

    for item in queries:
        started = time.perf_counter()
        rankings.append(list(search_fn(item, depth)))
        latencies.append((time.perf_counter() - started) * 1000)

    metrics = rm.score_rankings(rankings, gold, ks)

    return metrics, rankings, latencies


def rank_table(rows, rankings):
    """Per-query rank of the gold paper (None = outside the retrieved list)."""

    table = []

    for row, ranking in zip(rows, rankings):
        table.append({
            "query": row["query"],
            "style": row.get("style", "legacy"),
            "gold": row["paper_id"],
            "rank": rm.rank_of(ranking, row["paper_id"]),
        })

    return table


def summarize_run(name, params, metrics, latencies_ms):
    flat = dict(metrics)
    flat.update({f"latency_ms.{k}": v for k, v in rm.latency_summary(latencies_ms).items()})

    return {"name": name, "params": params, "metrics": flat}


def comparison_markdown(runs, headline=("Recall@1", "Recall@5", "Recall@10", "MRR@10", "NDCG@10")):
    """Small markdown table for docs / the evaluation report."""

    header = "| Configuration | " + " | ".join(headline) + " | p50 ms | p95 ms |"
    divider = "|---|" + "---|" * (len(headline) + 2)
    lines = [header, divider]

    for run in runs:
        m = run["metrics"]
        cells = [f"{m.get(h, float('nan')):.3f}" for h in headline]
        lines.append(
            f"| {run['name']} | " + " | ".join(cells)
            + f" | {m.get('latency_ms.p50', float('nan')):.2f}"
            + f" | {m.get('latency_ms.p95', float('nan')):.2f} |"
        )

    return "\n".join(lines)


# --------------------------------------------------
# Wiring to the real project
# --------------------------------------------------

def load_eval_set(path, limit=None):
    with open(path, encoding="utf-8") as handle:
        rows = json.load(handle)

    for row in rows:
        row.setdefault("style", "legacy")

    return rows[:limit] if limit else rows


def common_params(eval_path, rows, corpus_size, device):
    from services import experiment_tracking as et

    return {
        "eval_set": os.path.relpath(eval_path, ROOT),
        "eval_set_sha256": et.file_sha256(eval_path),
        "n_queries": len(rows),
        "corpus_size": corpus_size,
        "device": device,
        "depth": 50,
    }


def record(summary, rank_rows, experiment, enabled, tags=None):
    """Write JSON locally and (optionally) to MLflow."""

    from services import experiment_tracking as et

    os.makedirs(RESULTS_DIR, exist_ok=True)
    path = os.path.join(RESULTS_DIR, f"exp_{slug(experiment)}_{slug(summary['name'])}.json")

    with open(path, "w", encoding="utf-8") as handle:
        json.dump({**summary, "per_query": rank_table_slim(rank_rows)}, handle, indent=2)

    with et.start_run(experiment, summary["name"], tags=tags, enabled=enabled) as run:
        run.params(summary["params"])
        run.metrics(summary["metrics"])
        run.dict({**summary, "per_query": rank_rows}, "results.json")

        if run.active:
            print(f"  logged to MLflow run {run.run_id}")

    return path


def rank_table_slim(rows):
    return rows


def project_corpus(limit_papers=None):
    """(ids, texts, bm25 corpus) from MySQL via a minimal Flask app."""

    from flask import Flask

    from config import Config
    from models import db
    from models.paper import Paper
    from services import embedding_service as es

    app = Flask(__name__)
    app.config.from_object(Config)
    db.init_app(app)

    with app.app_context():
        rows = Paper.query.with_entities(
            Paper.id, Paper.title, Paper.categories, Paper.abstract
        ).order_by(Paper.id).all()

    if limit_papers:
        rows = rows[:limit_papers]

    ids = [r[0] for r in rows]
    texts = [es.build_document_text(r[1], r[2], r[3]) for r in rows]
    bm25_docs = [f"{r[1] or ''} {r[3] or ''}" for r in rows]

    return ids, texts, bm25_docs


def space_for_model(model_name, ids, texts, device, batch_size):
    """Embedding matrix for a model; cached on disk after the first run."""

    from services import embedding_service as es

    cache = os.path.join(ROOT, "embeddings_experiments", slug(model_name))
    vec_path = os.path.join(cache, "vectors.npy")
    ids_path = os.path.join(cache, "ids.json")

    if os.path.exists(vec_path) and os.path.exists(ids_path):
        with open(ids_path, encoding="utf-8") as handle:
            if json.load(handle) == ids:
                return np.load(vec_path), 0.0

    prefixes = KNOWN_MODELS.get(model_name, {"query_prefix": "", "doc_prefix": ""})
    model = es.load_encoder(model_name, device=device)
    doc_texts = texts

    if prefixes["doc_prefix"]:
        doc_texts = [f"{prefixes['doc_prefix']} {t}" for t in texts]

    started = time.perf_counter()
    matrix = es.encode_documents(model, doc_texts, batch_size=batch_size, progress=True)
    seconds = time.perf_counter() - started

    os.makedirs(cache, exist_ok=True)
    np.save(vec_path, matrix)

    with open(ids_path, "w", encoding="utf-8") as handle:
        json.dump(ids, handle)

    return matrix, seconds


def encode_queries(model_name, queries, device):
    from services import embedding_service as es

    prefix = KNOWN_MODELS.get(model_name, {}).get("query_prefix", "")
    model = es.load_encoder(model_name, device=device)
    texts = [f"{prefix} {q}" if prefix else q for q in queries]

    return es.encode_documents(model, texts, batch_size=64)


def bm25_rankings(bm25_docs, ids, queries, depth):
    from rank_bm25 import BM25Okapi

    tokenise = lambda text: re.findall(r"[a-z0-9]+", (text or "").lower())
    index = BM25Okapi([tokenise(d) for d in bm25_docs])

    def search(query, _depth):
        scores = index.get_scores(tokenise(query))
        order = np.argsort(-scores)[:depth]
        return [ids[i] for i in order if scores[i] > 0]

    return search


def run_embedding_models(args, rows, ids, texts, device):
    gold = [r["paper_id"] for r in rows]
    queries = [r["query"] for r in rows]
    base = common_params(args.eval_set, rows, len(ids), device)

    runs = []

    for name in [m.strip() for m in args.models.split(",") if m.strip()]:
        print(f"\n== embedding model: {name}")
        matrix, embed_seconds = space_for_model(name, ids, texts, device, args.batch_size)
        qvecs = encode_queries(name, queries, device)
        by_query = {q: v for q, v in zip(queries, qvecs)}

        metrics, rankings, lats = evaluate_search(
            queries, gold, lambda q, d: top_k_ids(matrix, ids, by_query[q], d),
            ks=DEFAULT_KS, depth=base["depth"],
        )

        params = {**base, "embedding_model": name, "embedding_dim": int(matrix.shape[1]),
                  "strategy": "dense", "backend": "numpy-exact",
                  **{f"prefix_{k}": v for k, v in KNOWN_MODELS.get(name, {}).items()},
                  "corpus_embed_seconds": round(embed_seconds, 1)}

        summary = summarize_run(name, params, metrics, lats)
        runs.append(summary)
        record(summary, rank_table(rows, rankings), "retrieval-embedding-models", not args.no_mlflow)
        print(json.dumps(summary["metrics"]))

    return runs


def run_backends(args, rows, device):
    from services import semantic_search as ss
    from services import vector_store as vs

    gold = [r["paper_id"] for r in rows]
    queries = [r["query"] for r in rows]
    store = vs.get_store()

    health = store.health()
    if not health["available"]:
        raise SystemExit(f"Qdrant is not reachable: {health['error']}")

    collection = store.settings.papers_collection
    info = store.collection_info(collection)
    base = common_params(args.eval_set, rows, int(ss.index.ntotal), device)
    base.update({"embedding_model": ss.EMBED_MODEL, "embedding_dim": int(ss.index.d),
                 "strategy": "dense", "qdrant_points": store.count(collection),
                 "faiss_index": type(ss.index).__name__})

    vectors = {q: ss.encode_query(q)[0] for q in queries}

    def faiss_search(q, depth):
        _, idx = ss.index.search(vectors[q].reshape(1, -1), depth)
        return [ss.paper_ids[i] for i in idx[0] if i != -1]

    def qdrant_search(exact):
        def run(q, depth):
            return [h.payload["arxiv_id"] for h in
                    store.search(collection, vectors[q], top_k=depth, exact=exact)]
        return run

    runs = []

    for name, fn, backend in (
        ("faiss-flat-l2", faiss_search, "faiss"),
        ("qdrant-hnsw", qdrant_search(False), "qdrant"),
        ("qdrant-exact", qdrant_search(True), "qdrant"),
    ):
        print(f"\n== backend: {name}")
        metrics, rankings, lats = evaluate_search(queries, gold, fn, depth=base["depth"])
        summary = summarize_run(name, {**base, "backend": backend}, metrics, lats)
        runs.append(summary)
        record(summary, rank_table(rows, rankings), "retrieval-backends", not args.no_mlflow)
        print(json.dumps(summary["metrics"]))

    return runs


def run_strategies(args, rows, ids, bm25_docs, device):
    from services import semantic_search as ss

    gold = [r["paper_id"] for r in rows]
    queries = [r["query"] for r in rows]
    base = common_params(args.eval_set, rows, len(ids), device)
    base.update({"embedding_model": ss.EMBED_MODEL, "embedding_dim": int(ss.index.d),
                 "backend": "faiss", "rrf_k": RRF_K})

    vectors = {q: ss.encode_query(q) for q in queries}
    bm25 = bm25_rankings(bm25_docs, ids, queries, base["depth"])

    def dense(q, depth):
        _, idx = ss.index.search(vectors[q], depth)
        return [ss.paper_ids[i] for i in idx[0] if i != -1]

    def hybrid(weights):
        return lambda q, depth: rrf_fuse(
            [dense(q, depth), bm25(q, depth)], weights=weights, depth=depth
        )[:depth]

    runs = []

    for name, fn, extra in (
        ("dense", dense, {"strategy": "dense"}),
        ("bm25", bm25, {"strategy": "bm25"}),
        ("hybrid-rrf-1.0-1.0", hybrid([1.0, 1.0]), {"strategy": "hybrid", "w_dense": 1.0, "w_bm25": 1.0}),
        ("hybrid-rrf-2.0-1.0", hybrid([2.0, 1.0]), {"strategy": "hybrid", "w_dense": 2.0, "w_bm25": 1.0}),
        ("hybrid-rrf-1.0-2.0", hybrid([1.0, 2.0]), {"strategy": "hybrid", "w_dense": 1.0, "w_bm25": 2.0}),
    ):
        print(f"\n== strategy: {name}")
        metrics, rankings, lats = evaluate_search(queries, gold, fn, depth=base["depth"])
        summary = summarize_run(name, {**base, **extra}, metrics, lats)
        runs.append(summary)
        record(summary, rank_table(rows, rankings), "retrieval-strategies", not args.no_mlflow)
        print(json.dumps(summary["metrics"]))

    return runs


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("experiment", choices=["embedding-models", "backends", "strategies", "all"])
    parser.add_argument("--eval-set", default=os.path.join(HERE, "eval_set.json"))
    parser.add_argument("--models", default="BAAI/bge-small-en-v1.5,sentence-transformers/all-MiniLM-L6-v2")
    parser.add_argument("--device", default="auto")
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--limit", type=int, default=None, help="only the first N queries")
    parser.add_argument("--no-mlflow", action="store_true")
    args = parser.parse_args()

    from services import embedding_service as es

    device = es.resolve_device(args.device)
    rows = load_eval_set(args.eval_set, args.limit)
    print(f"{len(rows)} queries, device={device}")

    ids = texts = bm25_docs = None
    summaries = {}

    if args.experiment in ("embedding-models", "strategies", "all"):
        ids, texts, bm25_docs = project_corpus()
        print(f"corpus: {len(ids)} papers")

    if args.experiment in ("embedding-models", "all"):
        summaries["embedding-models"] = run_embedding_models(args, rows, ids, texts, device)

    if args.experiment in ("backends", "all"):
        summaries["backends"] = run_backends(args, rows, device)

    if args.experiment in ("strategies", "all"):
        summaries["strategies"] = run_strategies(args, rows, ids, bm25_docs, device)

    os.makedirs(RESULTS_DIR, exist_ok=True)

    for name, runs in summaries.items():
        table = comparison_markdown(runs)
        out = os.path.join(RESULTS_DIR, f"comparison_{name}.md")

        with open(out, "w", encoding="utf-8") as handle:
            handle.write(table + "\n")

        print(f"\n{name}\n{table}\n(saved {out})")


if __name__ == "__main__":
    main()
