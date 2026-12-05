"""
Indexing, backfill and verification helpers for Qdrant collections.

Everything here operates on plain arrays and dicts (no Flask, no model), so
it can be tested with Qdrant's in-memory mode.  The CLI wrappers live in
``scripts/qdrant_sync.py`` and ``scripts/build_section_chunks.py``.

IMPORTANT: nothing in this module re-embeds the corpus.  Abstract vectors are
copied from the existing FAISS index, so Qdrant holds EXACTLY the vectors the
FAISS baseline searches.  Re-embedding would invalidate FAISS-vs-Qdrant
comparisons.
"""

from __future__ import annotations

import logging
import time

import numpy as np

from services import vector_store as vs
from services.chunking import TextChunk

log = logging.getLogger(__name__)


# --------------------------------------------------
# Abstract-level collection
# --------------------------------------------------

def index_papers(
    store,
    paper_ids,
    vectors,
    metadata,
    collection=None,
    recreate=False,
    batch_size=512,
):
    """
    Write one point per paper.

    ``vectors[i]`` must be the embedding of ``paper_ids[i]`` (this is the
    same positional contract as ``paper_ids.pkl`` and ``papers.index``).
    ``metadata`` maps arxiv_id -> dict(title, categories, update_date);
    papers without metadata are still indexed with an id-derived payload.

    Returns ``{"points": n, "seconds": s, "missing_metadata": m}``.
    """

    vectors = np.asarray(vectors, dtype="float32")

    if len(paper_ids) != len(vectors):
        raise ValueError(
            f"{len(paper_ids)} paper ids but {len(vectors)} vectors; "
            "paper_ids.pkl and the embeddings are out of sync"
        )

    if len(set(paper_ids)) != len(paper_ids):
        raise ValueError("paper_ids contains duplicates")

    collection = collection or store.settings.papers_collection

    if recreate and store.collection_exists(collection):
        store.delete_collection(collection)

    store.ensure_collection(
        collection,
        size=int(vectors.shape[1]),
        payload_indexes=vs.PAPER_PAYLOAD_INDEXES,
    )

    started = time.perf_counter()
    missing = 0

    ids, payloads = [], []

    for paper_id in paper_ids:

        meta = metadata.get(paper_id)

        if meta is None:
            missing += 1
            meta = {}

        ids.append(vs.paper_point_id(paper_id))

        payloads.append(
            vs.paper_payload(
                paper_id,
                meta.get("title", ""),
                meta.get("categories", ""),
                meta.get("update_date", ""),
            )
        )

    store.upsert(
        collection,
        ids=ids,
        vectors=vectors,
        payloads=payloads,
        batch_size=batch_size,
    )

    return {
        "points": len(ids),
        "seconds": round(time.perf_counter() - started, 3),
        "missing_metadata": missing,
    }


def verify_papers(
    store,
    paper_ids,
    vectors,
    collection=None,
    sample=200,
    seed=0,
    tolerance=1e-4,
):
    """
    Check the Qdrant <-> FAISS mapping.

    1. point count equals number of papers;
    2. for a random sample, the stored vector equals the FAISS vector for the
       same arXiv id (after the unit-length normalisation Cosine applies).

    Returns a dict; ``ok`` is True only when every check passes.
    """

    vectors = np.asarray(vectors, dtype="float32")
    collection = collection or store.settings.papers_collection

    count = store.count(collection)

    rng = np.random.default_rng(seed)

    positions = rng.choice(
        len(paper_ids),
        size=min(sample, len(paper_ids)),
        replace=False,
    )

    stored = store.retrieve_vectors(
        collection,
        [vs.paper_point_id(paper_ids[i]) for i in positions],
    )

    mismatches = []
    missing = []

    for position in positions:

        paper_id = paper_ids[position]
        point_id = vs.paper_point_id(paper_id)

        if point_id not in stored:
            missing.append(paper_id)
            continue

        expected = vectors[position]
        norm = np.linalg.norm(expected)
        expected = expected / norm if norm else expected

        actual = stored[point_id]
        norm = np.linalg.norm(actual)
        actual = actual / norm if norm else actual

        if float(np.max(np.abs(expected - actual))) > tolerance:
            mismatches.append(paper_id)

    return {
        "ok": (
            count == len(paper_ids)
            and not mismatches
            and not missing
        ),
        "qdrant_points": count,
        "expected_points": len(paper_ids),
        "sampled": int(len(positions)),
        "missing": missing[:10],
        "mismatched": mismatches[:10],
    }


# --------------------------------------------------
# Production chunk collection (page-based chunks stored in MySQL)
# --------------------------------------------------

def index_production_chunks(
    store,
    rows,
    vectors,
    paper_meta,
    collection=None,
    recreate=False,
    batch_size=512,
):
    """
    Backfill the production chunk collection.

    ``rows`` is a list of dicts with keys ``id`` (MySQL paper_chunks.id),
    ``paper_id``, ``chunk_index``, ``page_number``; ``vectors`` are the
    matching vectors taken from ``fulltext.index``.  The point id IS the
    MySQL chunk id, so retrieval can load text from MySQL.
    """

    vectors = np.asarray(vectors, dtype="float32")

    if len(rows) != len(vectors):
        raise ValueError("rows and vectors differ in length")

    if not rows:
        return {"points": 0, "seconds": 0.0}

    collection = collection or store.settings.chunks_collection

    if recreate and store.collection_exists(collection):
        store.delete_collection(collection)

    store.ensure_collection(
        collection,
        size=int(vectors.shape[1]),
        payload_indexes=vs.CHUNK_PAYLOAD_INDEXES,
    )

    started = time.perf_counter()

    payloads = []

    for row in rows:

        meta = paper_meta.get(row["paper_id"], {})

        base = vs.paper_payload(
            row["paper_id"],
            meta.get("title", ""),
            meta.get("categories", ""),
            meta.get("update_date", ""),
        )

        payloads.append(
            {
                "arxiv_id": row["paper_id"],
                "chunk_index": row["chunk_index"],
                "page_number": row["page_number"],
                "categories": base["categories"],
                "primary_category": base["primary_category"],
                "published_year": base["published_year"],
                "chunker": "page_char",
            }
        )

    store.upsert(
        collection,
        ids=[int(row["id"]) for row in rows],
        vectors=vectors,
        payloads=payloads,
        batch_size=batch_size,
    )

    return {
        "points": len(rows),
        "seconds": round(time.perf_counter() - started, 3),
    }


# --------------------------------------------------
# Experimental section-aware chunk collections
# --------------------------------------------------

def chunk_collection_name(prefix, config):
    """``paper_chunks_section`` + ``c400_o60`` -> ``paper_chunks_section_c400_o60``."""

    return f"{prefix}_{config.tag}"


def index_section_chunks(
    store,
    collection,
    paper_id,
    chunks: list[TextChunk],
    vectors,
    paper_meta=None,
    config=None,
):
    """
    Store section-aware chunks for ONE paper.

    Unlike the production collection these chunks have no MySQL row, so the
    chunk text is kept in the payload.  Point ids are deterministic UUIDs, so
    re-running the build overwrites instead of duplicating.
    """

    vectors = np.asarray(vectors, dtype="float32")

    if len(chunks) != len(vectors):
        raise ValueError("chunks and vectors differ in length")

    if not chunks:
        return 0

    store.ensure_collection(
        collection,
        size=int(vectors.shape[1]),
        payload_indexes=vs.CHUNK_PAYLOAD_INDEXES,
    )

    meta = paper_meta or {}

    base = vs.paper_payload(
        paper_id,
        meta.get("title", ""),
        meta.get("categories", ""),
        meta.get("update_date", ""),
    )

    ids, payloads = [], []

    for chunk in chunks:

        ids.append(vs.derived_point_id(collection, paper_id, chunk.index))

        payloads.append(
            {
                "arxiv_id": paper_id,
                "chunk_index": chunk.index,
                "section": chunk.section,
                "page_number": chunk.page_start,
                "page_end": chunk.page_end,
                "token_count": chunk.token_count,
                "text": chunk.text,
                "categories": base["categories"],
                "primary_category": base["primary_category"],
                "published_year": base["published_year"],
                "chunk_tokens": getattr(config, "chunk_tokens", None),
                "overlap_tokens": getattr(config, "overlap_tokens", None),
                "chunker": "section_token",
            }
        )

    # Upsert first, then drop stale chunks of this paper (e.g. a previous
    # run produced more chunks than this one).
    store.upsert(collection, ids=ids, vectors=vectors, payloads=payloads)
    store.delete_by_arxiv_id(collection, paper_id, keep_ids=ids)

    return len(ids)