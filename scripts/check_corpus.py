"""
Read-only status of the single retrieval corpus, with the exact next step.

    python scripts/check_corpus.py                  # target 35,000
    python scripts/check_corpus.py --expected 35000

Uses the real app objects (`from app import app`; there is no create_app).
Compares MySQL, the FAISS index + paper_ids.pkl and, when reachable, Qdrant.
"""

import argparse
import os
import sys

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, ROOT)


def plan_steps(mysql, faiss_ids, faiss_vectors, qdrant, expected):
    """Pure function: what to do next, in order.  ``qdrant`` may be None (not reachable / not used)."""

    steps = []

    if mysql is None:
        return ["MySQL is not reachable: check DB_* / DATABASE_URL in .env, then run this script again."]

    if mysql < expected:
        steps.append(
            f"MySQL has {mysql} papers, target is {expected}: import the remaining {expected - mysql} "
            "(scripts/import_papers_25k.py) and run this script again."
        )
        return steps

    if mysql > expected:
        steps.append(f"MySQL has {mysql} papers, MORE than the target {expected}: set --expected {mysql} if that is intended.")

    if faiss_ids is None or faiss_ids < mysql:
        have = faiss_ids or 0
        steps += [
            f"FAISS covers {have} of {mysql} papers: embed only the missing {mysql - have} (GPU is used automatically):",
            "    python scripts/build_embeddings_25k.py --dry-run",
            "    python scripts/build_embeddings_25k.py --device auto --batch-size 64",
            "Then restart the Flask app so it loads the bigger index.",
        ]
    elif faiss_ids != faiss_vectors:
        steps.append(f"FAISS has {faiss_vectors} vectors but {faiss_ids} ids: the index files are out of sync. "
                     "Restore embeddings/backup-*/ or rebuild.")

    if qdrant is not None and qdrant < mysql:
        steps += [
            f"Qdrant has {qdrant} of {mysql} papers:",
            "    python scripts/qdrant_sync.py --papers --verify",
        ]

    if not steps:
        steps.append("Everything matches. Optional deep check: python scripts/verify_index.py --expected %d" % mysql)

    return steps


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--expected", type=int, default=35000)
    args = parser.parse_args()

    from app import app
    from services.index_status import index_status

    with app.app_context():
        status = index_status()

    qdrant = None

    try:
        from services import vector_store as vs

        store = vs.get_store()

        if store.health()["available"]:
            qdrant = store.count(store.settings.papers_collection)
    except Exception:
        pass

    print(f"MySQL papers      : {status['mysql_papers']}")
    print(f"FAISS vectors     : {status['faiss_vectors']}")
    print(f"paper_ids.pkl ids : {status['faiss_ids']}")
    print(f"Qdrant papers     : {qdrant if qdrant is not None else 'not reachable / not used'}")
    print(f"Target            : {args.expected}")

    for issue in status["issues"]:
        print(f"! {issue}")

    print("\nNext:")

    for step in plan_steps(status["mysql_papers"], status["faiss_ids"], status["faiss_vectors"], qdrant, args.expected):
        print(" ", step)

    sys.exit(0 if (status["consistent"] and status["mysql_papers"] == args.expected) else 1)


if __name__ == "__main__":
    main()
