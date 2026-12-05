"""
Verify MySQL <-> FAISS <-> Qdrant consistency (read-only).

    python scripts/verify_index.py                    # 35,000 expected, 2,000-paper search sample
    python scripts/verify_index.py --expected 35000 --full-search
    python scripts/verify_index.py --json evaluation/results/index_verification.json

Exit code 0 only when every check passes.
"""

import argparse
import json
import os
import sys
import time

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, ROOT)

from flask import Flask

from config import Config
from models import db
from models.paper import Paper
from services import index_integrity as ii
from services import index_manager as im
from services import vector_store as vs

EMB_DIR = os.getenv("EMBEDDINGS_DIR", "embeddings")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--expected", type=int, default=35000)
    parser.add_argument("--sample", type=int, default=2000)
    parser.add_argument("--full-search", action="store_true",
                        help="query every paper with its own vector (slower)")
    parser.add_argument("--json", default=None, help="also write the report here")
    args = parser.parse_args()

    app = Flask(__name__)
    app.config.from_object(Config)
    db.init_app(app)

    with app.app_context():
        rows = Paper.query.with_entities(
            Paper.id, Paper.title, Paper.authors, Paper.abstract,
            Paper.categories, Paper.update_date,
        ).all()

    index, paper_ids = im.load_index(EMB_DIR)
    vectors = index.reconstruct_n(0, index.ntotal).astype("float32")

    store = vs.get_store()
    health = store.health()

    if not health["available"]:
        raise SystemExit(f"Qdrant is not reachable: {health['error']}")

    started = time.perf_counter()

    report = ii.run_all(
        store, rows, index.d, index.ntotal, paper_ids, vectors,
        expected_count=args.expected, sample=args.sample,
        full_search=args.full_search,
    )
    report["seconds"] = round(time.perf_counter() - started, 1)

    print(json.dumps(report, indent=2))

    if args.json:
        os.makedirs(os.path.dirname(os.path.abspath(args.json)), exist_ok=True)
        with open(args.json, "w", encoding="utf-8") as handle:
            json.dump(report, handle, indent=2)

    raise SystemExit(0 if report["ok"] else 1)


if __name__ == "__main__":
    main()
