"""
Backfill Qdrant from the EXISTING FAISS indexes and verify the mapping.

No embeddings are regenerated: vectors are read back out of
``embeddings/papers.index`` (and ``embeddings/fulltext.index``), so Qdrant
holds exactly what the FAISS baseline searches.

Run from the project root (next to app.py), Windows CMD:

    set QDRANT_URL=http://localhost:6333
    python scripts/qdrant_sync.py --papers --verify
    python scripts/qdrant_sync.py --chunks
    python scripts/qdrant_sync.py --papers --chunks --recreate

    python scripts/qdrant_sync.py --status        (collection sizes, health)

Embedded mode without Docker (single process only):

    set QDRANT_PATH=embeddings\\qdrant_local
"""

import argparse
import json
import os
import pickle
import sys
import time

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, ROOT)

import faiss
import numpy as np
from flask import Flask

from config import Config
from models import db
from models.paper import Paper
from models.paper_chunk import PaperChunk
from services import qdrant_indexing as qi
from services import vector_store as vs

EMB_DIR = os.getenv("EMBEDDINGS_DIR", "embeddings")


def make_app():
    """Minimal Flask app: DB access only, no embedding model is loaded."""

    app = Flask(__name__)
    app.config.from_object(Config)
    db.init_app(app)
    return app


def load_faiss_papers():
    index = faiss.read_index(os.path.join(EMB_DIR, "papers.index"))

    with open(os.path.join(EMB_DIR, "paper_ids.pkl"), "rb") as handle:
        paper_ids = pickle.load(handle)

    if index.ntotal != len(paper_ids):
        raise SystemExit(
            f"papers.index has {index.ntotal} vectors but paper_ids.pkl has "
            f"{len(paper_ids)} ids. Fix this before syncing."
        )

    vectors = index.reconstruct_n(0, index.ntotal).astype("float32")

    return paper_ids, vectors


def sync_papers(store, recreate, batch_size):
    paper_ids, vectors = load_faiss_papers()

    print(f"FAISS: {len(paper_ids)} papers, dimension {vectors.shape[1]}")

    with make_app().app_context():
        rows = Paper.query.with_entities(
            Paper.id, Paper.title, Paper.categories, Paper.update_date
        ).all()

    metadata = {
        row[0]: {
            "title": row[1],
            "categories": row[2],
            "update_date": row[3],
        }
        for row in rows
    }

    result = qi.index_papers(
        store,
        paper_ids,
        vectors,
        metadata,
        recreate=recreate,
        batch_size=batch_size,
    )

    print(json.dumps(result, indent=2))

    if result["missing_metadata"]:
        print(
            f"WARNING: {result['missing_metadata']} papers in the FAISS "
            "index are not in MySQL; they were indexed without metadata."
        )

    return paper_ids, vectors


def sync_chunks(store, recreate, batch_size):
    path = os.path.join(EMB_DIR, "fulltext.index")

    if not os.path.exists(path):
        print("No fulltext.index found: nothing to sync for chunks.")
        return

    index = faiss.read_index(path)

    app = make_app()

    with app.app_context():

        chunk_rows = PaperChunk.query.with_entities(
            PaperChunk.id,
            PaperChunk.paper_id,
            PaperChunk.chunk_index,
            PaperChunk.page_number,
        ).all()

        paper_rows = Paper.query.with_entities(
            Paper.id, Paper.title, Paper.categories, Paper.update_date
        ).all()

    paper_meta = {
        row[0]: {
            "title": row[1],
            "categories": row[2],
            "update_date": row[3],
        }
        for row in paper_rows
    }

    rows, vectors, skipped = [], [], 0

    for chunk_id, paper_id, chunk_index, page_number in chunk_rows:

        try:
            vector = index.reconstruct(int(chunk_id))
        except RuntimeError:
            # In MySQL but not embedded yet; the app recovers these on the
            # next full-text search (sync_missing_chunks), then re-run this.
            skipped += 1
            continue

        rows.append(
            {
                "id": chunk_id,
                "paper_id": paper_id,
                "chunk_index": chunk_index,
                "page_number": page_number,
            }
        )
        vectors.append(vector)

    print(
        f"MySQL chunks: {len(chunk_rows)}, "
        f"embedded in FAISS: {len(rows)}, skipped: {skipped}"
    )

    if not rows:
        return

    result = qi.index_production_chunks(
        store,
        rows,
        np.vstack(vectors).astype("float32"),
        paper_meta,
        recreate=recreate,
        batch_size=batch_size,
    )

    print(json.dumps(result, indent=2))


def print_status(store):
    print(json.dumps(store.health(), indent=2))

    for name in (
        store.settings.papers_collection,
        store.settings.chunks_collection,
    ):
        try:
            print(json.dumps(store.collection_info(name)))
        except vs.VectorStoreError as exc:
            print(f"{name}: {exc}")


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--papers", action="store_true",
                        help="sync abstract vectors (papers_abstract)")
    parser.add_argument("--chunks", action="store_true",
                        help="sync full-text chunk vectors (paper_chunks)")
    parser.add_argument("--verify", action="store_true",
                        help="check Qdrant against FAISS (use with --papers)")
    parser.add_argument("--status", action="store_true",
                        help="print health and collection sizes")
    parser.add_argument("--recreate", action="store_true",
                        help="drop and recreate the collection first")
    parser.add_argument("--batch-size", type=int, default=512)
    args = parser.parse_args()

    store = vs.get_store()

    if args.status:
        print_status(store)

    if not (args.papers or args.chunks):
        if not args.status:
            parser.print_help()
        return

    health = store.health()

    if not health["available"]:
        raise SystemExit(f"Qdrant is not reachable: {health['error']}")

    started = time.perf_counter()

    paper_ids = vectors = None

    if args.papers:
        paper_ids, vectors = sync_papers(
            store, args.recreate, args.batch_size
        )

    if args.chunks:
        sync_chunks(store, args.recreate, args.batch_size)

    if args.verify:

        if paper_ids is None:
            paper_ids, vectors = load_faiss_papers()

        report = qi.verify_papers(store, paper_ids, vectors)
        print(json.dumps(report, indent=2))

        if not report["ok"]:
            raise SystemExit("VERIFICATION FAILED")

    print(f"Done in {time.perf_counter() - started:.1f}s")


if __name__ == "__main__":
    main()