"""
Qdrant integration layer for the existing retrieval pipeline.

This module sits between ``rag_service`` / ``fulltext_service`` and
``vector_store``.  Its job is to make Qdrant OPTIONAL and SAFE:

* ``RAG_VECTOR_BACKEND=faiss`` (default)  -> nothing here is ever used.
* ``RAG_VECTOR_BACKEND=qdrant``           -> Qdrant answers dense queries.
  If Qdrant is down, the collection is missing or it returns nothing, the
  functions return ``None`` and the caller falls back to FAISS.

After a failure Qdrant is skipped for ``QDRANT_COOLDOWN_SECONDS`` so an
outage costs one timeout, not one timeout per request.

Environment variables
---------------------
RAG_VECTOR_BACKEND         faiss | qdrant                (default: faiss)
QDRANT_DUAL_WRITE          1 | 0   also write new full-text chunks to Qdrant
                           (default: on when RAG_VECTOR_BACKEND=qdrant)
QDRANT_COOLDOWN_SECONDS    seconds to skip Qdrant after a failure (default 30)
QDRANT_URL, QDRANT_API_KEY, QDRANT_PATH, QDRANT_TIMEOUT, QDRANT_PREFER_GRPC,
QDRANT_COLLECTION_PAPERS, QDRANT_COLLECTION_CHUNKS, QDRANT_EXACT
                           see services/vector_store.py
"""

from __future__ import annotations

import logging
import os
import threading
import time

from services import semantic_search
from services import vector_store as vs
from services.vector_store import (
    VectorStoreError,
    cosine_to_squared_l2,
    paper_payload,
)

log = logging.getLogger(__name__)


# --------------------------------------------------
# Switches
# --------------------------------------------------

def backend_name():
    return os.getenv("RAG_VECTOR_BACKEND", "faiss").strip().lower()


def qdrant_selected():
    return backend_name() == "qdrant"


def dual_write_enabled():
    value = os.getenv("QDRANT_DUAL_WRITE")

    if value is None:
        return qdrant_selected()

    return value.strip().lower() in ("1", "true", "yes", "on")


# --------------------------------------------------
# Failure cooldown
# --------------------------------------------------

_cooldown_lock = threading.Lock()
_unavailable_until = 0.0


def _cooldown_seconds():
    return float(os.getenv("QDRANT_COOLDOWN_SECONDS", "30"))


def _mark_unavailable(reason):
    global _unavailable_until

    with _cooldown_lock:
        _unavailable_until = time.monotonic() + _cooldown_seconds()

    log.warning(
        "Qdrant disabled for %.0fs, falling back to FAISS: %s",
        _cooldown_seconds(),
        reason,
    )


def reset_cooldown():
    global _unavailable_until

    with _cooldown_lock:
        _unavailable_until = 0.0


def _in_cooldown():
    with _cooldown_lock:
        return time.monotonic() < _unavailable_until


def in_cooldown():
    """Public alias: True while Qdrant is skipped after a recent failure."""

    return _in_cooldown()


def use_qdrant():
    """True when Qdrant is selected AND not in a post-failure cooldown."""

    return qdrant_selected() and not _in_cooldown()


# --------------------------------------------------
# Abstract-level dense retrieval
# --------------------------------------------------

def dense_paper_hits(question, top_k, filters=None):
    """
    Nearest papers for a question: ``[(arxiv_id, cosine_similarity), ...]``.

    Returns ``None`` when Qdrant could not answer (the caller must fall back
    to FAISS).  Returns a list otherwise.
    """

    store = vs.get_store()

    try:
        query = semantic_search.encode_query(question)[0]

        hits = store.search(
            store.settings.papers_collection,
            query,
            top_k=top_k,
            filters=filters,
        )

    except VectorStoreError as exc:
        _mark_unavailable(exc)
        return None

    # A non-empty collection always returns up to top_k hits for an
    # unfiltered query.  Zero hits therefore means "not populated yet".
    if not hits and (filters is None or filters.is_empty()):
        _mark_unavailable(
            f"collection '{store.settings.papers_collection}' returned no "
            "results (not synced?)"
        )
        return None

    return [
        (hit.payload.get("arxiv_id"), hit.score)
        for hit in hits
        if hit.payload.get("arxiv_id")
    ]


# --------------------------------------------------
# Chunk-level retrieval
# --------------------------------------------------

def search_chunks(question, paper_ids, top_k, filters=None):
    """
    Best full-text chunks restricted to ``paper_ids``.

    Returns ``[(chunk_id, squared_l2_distance), ...]`` best first, where
    ``chunk_id`` is the MySQL ``paper_chunks.id`` (the Qdrant point id), so
    callers can load the text from MySQL exactly like the FAISS path does.

    Returns ``None`` when Qdrant cannot answer: unavailable, collection
    missing, or no chunks synced for these papers.
    """

    if not paper_ids:
        return []

    store = vs.get_store()

    combined = vs.SearchFilters(
        arxiv_ids=list(paper_ids),
        categories=getattr(filters, "categories", None),
        year_min=getattr(filters, "year_min", None),
        year_max=getattr(filters, "year_max", None),
    )

    try:
        query = semantic_search.encode_query(question)[0]

        hits = store.search(
            store.settings.chunks_collection,
            query,
            top_k=top_k,
            filters=combined,
        )

    except VectorStoreError as exc:
        _mark_unavailable(exc)
        return None

    if not hits:
        # The paper filter matches any chunk, so zero hits means these
        # papers have no chunks in Qdrant yet (run scripts/qdrant_sync.py).
        log.info(
            "Qdrant has no chunks for %d papers; using FAISS full-text index",
            len(paper_ids),
        )
        return None

    results = []

    for hit in hits:
        try:
            chunk_id = int(hit.id)
        except (TypeError, ValueError):
            continue            # experimental UUID collections are not used here

        results.append((chunk_id, cosine_to_squared_l2(hit.score)))

    return results or None


def chunk_payload(chunk, paper):
    """Payload for one production (page-based) chunk."""

    base = paper_payload(
        chunk.paper_id,
        getattr(paper, "title", ""),
        getattr(paper, "categories", ""),
        getattr(paper, "update_date", ""),
    )

    return {
        "arxiv_id": chunk.paper_id,
        "chunk_index": chunk.chunk_index,
        "page_number": chunk.page_number,
        "categories": base["categories"],
        "primary_category": base["primary_category"],
        "published_year": base["published_year"],
        "chunker": "page_char",
    }


def dual_write_chunks(chunks, vectors, paper_lookup=None):
    """
    Best-effort mirror of newly indexed chunks into Qdrant.

    Never raises: the FAISS index and MySQL are the source of truth for the
    request path, and ``scripts/qdrant_sync.py`` can always backfill.

    ``paper_lookup(paper_id) -> Paper | None`` supplies metadata for payloads.
    """

    if not chunks or not dual_write_enabled() or _in_cooldown():
        return False

    try:
        store = vs.get_store()
        collection = store.settings.chunks_collection

        store.ensure_collection(
            collection,
            size=int(vectors.shape[1]),
            payload_indexes=vs.CHUNK_PAYLOAD_INDEXES,
        )

        if paper_lookup is None:
            from models.paper import Paper

            def paper_lookup(paper_id):
                return Paper.query.get(paper_id)

        papers = {}
        payloads = []

        for chunk in chunks:
            if chunk.paper_id not in papers:
                papers[chunk.paper_id] = paper_lookup(chunk.paper_id)

            payloads.append(chunk_payload(chunk, papers[chunk.paper_id]))

        chunk_ids = [int(chunk.id) for chunk in chunks]

        store.upsert(
            collection,
            ids=chunk_ids,
            vectors=vectors,
            payloads=payloads,
        )

        # A re-indexed paper gets new MySQL chunk ids.  Upsert first, then
        # remove that paper's stale points, so it is never left empty.
        for paper_id in papers:
            store.delete_by_arxiv_id(
                collection,
                paper_id,
                keep_ids=chunk_ids,
            )

        return True

    except VectorStoreError as exc:
        _mark_unavailable(exc)
        return False

    except Exception:
        log.exception("Qdrant dual-write failed (FAISS index is unaffected)")
        return False
