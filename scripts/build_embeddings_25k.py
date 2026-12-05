"""
Embed ONLY the papers that are in MySQL but not yet in the FAISS baseline,
append them to the FAISS index, and (optionally) sync Qdrant.

The 10,000 papers that already have vectors are never embedded again.
Vectors are produced exactly like ``scripts/rebuild_embeddings.py`` did
(same text template, BGE-small, L2-normalised, fp32) so old and new vectors
live in the same vector space.

Run from the project root (next to app.py), Windows CMD:

    python scripts/build_embeddings_25k.py --dry-run
    python scripts/build_embeddings_25k.py --device auto --batch-size 64
    python scripts/build_embeddings_25k.py --sync-qdrant --verify

Resumable: encoded shards are saved to embeddings/_pending/ before the index
is touched.  If the run is interrupted, run the same command again and the
finished shards are reused instead of being recomputed.

Other options:
    --shard-size 2048     papers per checkpoint file
    --fp16                half precision on CUDA (faster, ~1e-3 different vectors)
    --limit N             only the first N missing papers (smoke test)
    --no-backup           skip the backup-<timestamp> copy of the old index
"""

import argparse
import json
import os
import sys
import time

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, ROOT)

import numpy as np
from flask import Flask

from config import Config
from models import db
from models.paper import Paper
from services import embedding_service as es
from services import index_manager as im

EMB_DIR = os.getenv("EMBEDDINGS_DIR", "embeddings")
PENDING_DIR = os.path.join(EMB_DIR, "_pending")


def make_app():
    app = Flask(__name__)
    app.config.from_object(Config)
    db.init_app(app)
    return app


def model_name():
    """Use the model recorded next to the existing index (meta.json)."""

    path = os.path.join(EMB_DIR, "meta.json")

    if os.path.exists(path):
        with open(path, encoding="utf-8") as handle:
            return json.load(handle).get("model", es.DEFAULT_MODEL)

    return es.DEFAULT_MODEL


def load_missing(limit=None):
    """[(id, text)] for papers in MySQL that are not in the FAISS index."""

    _, indexed = im.load_index(EMB_DIR)

    with make_app().app_context():
        rows = Paper.query.with_entities(
            Paper.id, Paper.title, Paper.categories, Paper.abstract
        ).all()

    by_id = {r[0]: r for r in rows}

    todo = im.missing_ids(by_id.keys(), indexed)

    orphans = len(set(indexed) - set(by_id))

    if limit:
        todo = todo[:limit]

    items = [
        (pid, es.build_document_text(by_id[pid][1], by_id[pid][2], by_id[pid][3]))
        for pid in todo
    ]

    return items, {"mysql_papers": len(rows), "indexed": len(indexed),
                   "missing": len(todo), "indexed_but_not_in_mysql": orphans}


def shard_path(number):
    return os.path.join(PENDING_DIR, f"shard_{number:05d}.npz")


def run(args):
    items, stats = load_missing(args.limit)
    print(json.dumps(stats, indent=2))

    if not items:
        print("Nothing to embed: every MySQL paper is already in the FAISS index.")
        return stats

    ids = [pid for pid, _ in items]
    texts = [text for _, text in items]

    print("GPU:", json.dumps(es.gpu_info()))

    if args.dry_run:
        print(f"[dry-run] would embed {len(ids)} papers; nothing written.")
        return stats

    os.makedirs(PENDING_DIR, exist_ok=True)

    shards = (len(ids) + args.shard_size - 1) // args.shard_size

    # A shard is only reusable when it covers the same ids as this run.
    done = set()
    for number in range(shards):
        path = shard_path(number)
        if os.path.exists(path):
            with np.load(path, allow_pickle=False) as saved:
                expected = ids[number * args.shard_size:(number + 1) * args.shard_size]
                if list(saved["ids"]) == expected:
                    done.add(number)

    print(f"{shards} shards, {len(done)} already finished (reused, not recomputed)")

    started = time.perf_counter()

    if len(done) < shards:
        model = es.load_encoder(model_name(), device=args.device, fp16=args.fp16)

        for number in range(shards):
            if number in done:
                continue

            lo = number * args.shard_size
            hi = lo + args.shard_size

            t0 = time.perf_counter()
            vectors = es.encode_documents(model, texts[lo:hi], batch_size=args.batch_size)
            seconds = time.perf_counter() - t0

            tmp = shard_path(number) + ".tmp.npz"
            np.savez(tmp, ids=np.array(ids[lo:hi]), vectors=vectors)
            os.replace(tmp, shard_path(number))

            info = es.gpu_info()
            print(
                f"shard {number + 1}/{shards}: {len(vectors)} papers in {seconds:.1f}s "
                f"({len(vectors) / max(seconds, 1e-9):.0f}/s)"
                + (f", GPU mem {info.get('allocated_mb')} MB allocated" if info.get("cuda") else "")
            )

    all_vectors = []
    for number in range(shards):
        with np.load(shard_path(number), allow_pickle=False) as saved:
            all_vectors.append(saved["vectors"])

    vectors = np.vstack(all_vectors).astype("float32")

    result = im.append_vectors(EMB_DIR, ids, vectors, backup=not args.no_backup)
    print("FAISS updated:", json.dumps(result))

    for number in range(shards):
        os.remove(shard_path(number))

    print(f"Embedding + index update took {time.perf_counter() - started:.1f}s")
    print("Restart the Flask app so it loads the bigger index.")

    stats["added"] = result["added"]
    stats["faiss_total"] = result["total"]

    return stats


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--device", default="auto", help="auto | cuda | cpu")
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--shard-size", type=int, default=2048)
    parser.add_argument("--fp16", action="store_true")
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--no-backup", action="store_true")
    parser.add_argument("--sync-qdrant", action="store_true",
                        help="after indexing, upsert all vectors into Qdrant (idempotent)")
    parser.add_argument("--verify", action="store_true",
                        help="with --sync-qdrant: check Qdrant against FAISS")
    args = parser.parse_args()

    run(args)

    if args.sync_qdrant and not args.dry_run:
        import qdrant_sync  # scripts/qdrant_sync.py (same folder)

        from services import vector_store as vs

        store = vs.get_store()
        health = store.health()

        if not health["available"]:
            raise SystemExit(f"Qdrant is not reachable: {health['error']}")

        paper_ids, vectors = qdrant_sync.sync_papers(store, False, 512)

        if args.verify:
            from services import qdrant_indexing as qi

            report = qi.verify_papers(store, paper_ids, vectors)
            print(json.dumps(report, indent=2))

            if not report["ok"]:
                raise SystemExit("VERIFICATION FAILED")


if __name__ == "__main__":
    # make `import qdrant_sync` work when run as `python scripts/build_embeddings_25k.py`
    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
    main()
