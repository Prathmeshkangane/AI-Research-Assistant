"""
Consistency checks across MySQL, FAISS and Qdrant (Phase 1 / Phase 6).

Everything takes plain Python objects so it can be unit-tested with Qdrant's
in-memory mode.  ``scripts/verify_index.py`` is the command-line wrapper.

Each check returns ``{"ok": bool, ...details}``; ``run_all`` combines them.
Nothing here modifies any data.
"""

from __future__ import annotations

import random
from collections import Counter

import numpy as np

from services import vector_store as vs


def check_mysql(rows, expected_count=None):
    """
    ``rows`` = [(id, title, authors, abstract, categories, update_date), ...].
    Verifies uniqueness and required metadata.
    """

    ids = [r[0] for r in rows]
    dupes = [i for i, c in Counter(ids).items() if c > 1]

    missing = Counter()
    for _id, title, authors, abstract, categories, _date in rows:
        if not (title or "").strip():
            missing["title"] += 1
        if not (authors or "").strip():
            missing["authors"] += 1
        if not (abstract or "").strip():
            missing["abstract"] += 1
        if not (categories or "").strip():
            missing["categories"] += 1

    ok = not dupes and not missing
    if expected_count is not None:
        ok = ok and len(ids) == expected_count

    return {
        "ok": ok,
        "records": len(ids),
        "expected": expected_count,
        "unique_ids": len(set(ids)),
        "duplicate_ids": dupes[:10],
        "missing_metadata": dict(missing),
    }


def check_faiss(index_dim, index_total, faiss_ids, mysql_ids, expected_dim=vs.EMBEDDING_DIMENSIONS):
    mysql_ids = set(mysql_ids)
    faiss_set = set(faiss_ids)

    return {
        "ok": (
            index_dim == expected_dim
            and index_total == len(faiss_ids) == len(faiss_set)
            and faiss_set == mysql_ids
        ),
        "dimension": index_dim,
        "vectors": index_total,
        "ids": len(faiss_ids),
        "unique_ids": len(faiss_set),
        "in_mysql_not_faiss": len(mysql_ids - faiss_set),
        "in_faiss_not_mysql": len(faiss_set - mysql_ids),
    }


def check_qdrant(store, mysql_ids, collection=None, expected_dim=vs.EMBEDDING_DIMENSIONS, batch=2000):
    """Count, dimension, duplicate points and id coverage (scrolls payloads only)."""

    collection = collection or store.settings.papers_collection
    info = store.collection_info(collection)

    # ``points_count`` in collection info is APPROXIMATE (it can include old
    # point versions right after an upsert: 54,640 reported for 35,000 real
    # points in a test).  The exact count is the one to trust.
    exact_points = store.count(collection)

    seen = Counter()
    offset = None

    while True:
        points, offset = store.client.scroll(
            collection_name=collection,
            limit=batch,
            offset=offset,
            with_payload=["arxiv_id"],
            with_vectors=False,
        )

        for point in points:
            seen[(point.payload or {}).get("arxiv_id")] += 1

        if offset is None:
            break

    mysql_ids = set(mysql_ids)
    qdrant_ids = set(k for k in seen if k)

    duplicates = [k for k, c in seen.items() if c > 1]
    no_payload = seen.get(None, 0)

    return {
        "ok": (
            info["size"] == expected_dim
            and str(info["distance"]).lower() == "cosine"
            and exact_points == len(mysql_ids)
            and not duplicates
            and not no_payload
            and qdrant_ids == mysql_ids
        ),
        "collection": collection,
        "points": exact_points,
        "points_count_reported_by_info": info["points_count"],
        "dimension": info["size"],
        "distance": info["distance"],
        "unique_arxiv_ids": len(qdrant_ids),
        "duplicate_arxiv_ids": duplicates[:10],
        "points_without_arxiv_id": no_payload,
        "in_mysql_not_qdrant": len(mysql_ids - qdrant_ids),
        "in_qdrant_not_mysql": len(qdrant_ids - mysql_ids),
    }


def check_metadata_mapping(store, mysql_meta, collection=None, sample=500, seed=0):
    """
    Payload of a random sample of points must match MySQL
    (title, categories, published_year derived from the id).
    ``mysql_meta`` = {id: {"title", "categories", "update_date"}}.
    """

    collection = collection or store.settings.papers_collection
    ids = sorted(mysql_meta)
    rng = random.Random(seed)
    chosen = rng.sample(ids, min(sample, len(ids)))

    points = store.client.retrieve(
        collection_name=collection,
        ids=[vs.paper_point_id(i) for i in chosen],
        with_payload=True,
        with_vectors=False,
    )
    by_id = {(p.payload or {}).get("arxiv_id"): p.payload for p in points}

    wrong, absent = [], []

    for pid in chosen:
        payload = by_id.get(pid)

        if payload is None:
            absent.append(pid)
            continue

        expected = vs.paper_payload(
            pid,
            mysql_meta[pid].get("title", ""),
            mysql_meta[pid].get("categories", ""),
            mysql_meta[pid].get("update_date", ""),
        )

        for key in ("title", "categories", "published_year", "update_year"):
            if payload.get(key) != expected[key]:
                wrong.append((pid, key))
                break

    return {
        "ok": not wrong and not absent,
        "sampled": len(chosen),
        "absent": absent[:10],
        "wrong_payload": wrong[:10],
    }


def check_searchable(store, paper_ids, vectors, collection=None, sample=2000, seed=0, top_k=1, exact=True):
    """
    A paper is "searchable" when querying with its own vector returns it as
    the best hit.  ``sample=None`` checks every paper.
    """

    collection = collection or store.settings.papers_collection
    vectors = np.asarray(vectors, dtype="float32")
    positions = list(range(len(paper_ids)))

    if sample is not None and sample < len(positions):
        positions = random.Random(seed).sample(positions, sample)

    failures = []

    for position in positions:
        hits = store.search(collection, vectors[position], top_k=top_k, exact=exact)
        got = [h.payload.get("arxiv_id") for h in hits]

        if paper_ids[position] not in got:
            failures.append(paper_ids[position])

    return {
        "ok": not failures,
        "checked": len(positions),
        "of_total": len(paper_ids),
        "not_found": failures[:10],
        "not_found_count": len(failures),
    }


def run_all(store, mysql_rows, faiss_index_dim, faiss_total, faiss_ids, vectors,
            expected_count=None, sample=2000, full_search=False,
            expected_dim=vs.EMBEDDING_DIMENSIONS):
    """
    Default (sampled) searchability check is STRICT: exact search, own paper
    must be the top-1 hit - this proves the id <-> vector mapping.
    ``full_search=True`` sweeps every paper through the production HNSW path
    and accepts the paper anywhere in the top 5, because HNSW is approximate
    (in a 35,000-vector synthetic test 6 vectors were not their own top-1).
    """
    mysql_ids = [r[0] for r in mysql_rows]
    meta = {r[0]: {"title": r[1], "categories": r[4], "update_date": r[5]} for r in mysql_rows}

    report = {
        "mysql": check_mysql(mysql_rows, expected_count),
        "faiss": check_faiss(faiss_index_dim, faiss_total, faiss_ids, mysql_ids, expected_dim),
        "qdrant": check_qdrant(store, mysql_ids, expected_dim=expected_dim),
        "metadata_mapping": check_metadata_mapping(store, meta, sample=min(sample, 500)),
        "searchable": (
            check_searchable(store, faiss_ids, vectors, sample=None, top_k=5, exact=False)
            if full_search else
            check_searchable(store, faiss_ids, vectors, sample=sample, top_k=1, exact=True)
        ),
    }

    report["ok"] = all(section["ok"] for section in report.values())

    return report
