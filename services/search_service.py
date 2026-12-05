"""
Paper search used by /search and /api/search.

Backends
--------
``faiss``   exact FAISS search - the original baseline
``qdrant``  Qdrant search; supports year / category / id filters natively

``backend=None`` follows ``RAG_VECTOR_BACKEND`` (default faiss), so the
existing /search page behaves exactly as before until Qdrant is switched on.
If Qdrant is selected but cannot answer, the search silently falls back to
FAISS and the result says so (``fallback=True``) - the user still gets results.
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field
from typing import List, Optional

from models.paper import Paper
from services import qdrant_retrieval
from services.semantic_search import semantic_search


@dataclass
class SearchHit:
    paper: Paper
    score: Optional[float] = None       # cosine similarity (1.0 = identical)


@dataclass
class SearchResult:
    query: str
    backend: str = "faiss"
    requested_backend: str = "faiss"
    fallback: bool = False
    latency_ms: float = 0.0
    hits: List[SearchHit] = field(default_factory=list)

    @property
    def papers(self):
        return [h.paper for h in self.hits]


def _fetch_in_order(ids):
    if not ids:
        return {}

    return {p.id: p for p in Paper.query.filter(Paper.id.in_(ids)).all()}


def search_papers(query, top_k=20, backend=None, filters=None):
    query = (query or "").strip()
    top_k = max(1, min(int(top_k), 100))

    requested = (backend or ("qdrant" if qdrant_retrieval.use_qdrant() else "faiss")).strip().lower()

    if requested not in ("faiss", "qdrant"):
        raise ValueError("backend must be 'faiss' or 'qdrant'")

    result = SearchResult(query=query, requested_backend=requested)

    if not query:
        return result

    started = time.perf_counter()
    has_filters = filters is not None and not filters.is_empty()

    if requested == "qdrant" and not qdrant_retrieval.in_cooldown():
        hits = qdrant_retrieval.dense_paper_hits(query, top_k=top_k, filters=filters)

        if hits is not None:
            by_id = _fetch_in_order([pid for pid, _ in hits])
            result.backend = "qdrant"
            result.hits = [SearchHit(by_id[pid], round(float(score), 4))
                           for pid, score in hits if pid in by_id]
            result.latency_ms = (time.perf_counter() - started) * 1000

            return result

    result.backend = "faiss"
    result.fallback = requested == "qdrant"

    if has_filters:
        # Imported here: rag_service pulls in the LLM stack.
        from services.rag_service import dense_retrieve

        ids = dense_retrieve(query, top_k=top_k, filters=filters, backend="faiss", min_similarity=0.0)
        by_id = _fetch_in_order(ids)
        result.hits = [SearchHit(by_id[i]) for i in ids if i in by_id]
    else:
        pairs = semantic_search(query, top_k=top_k, return_scores=True)
        result.hits = [SearchHit(p, round(1 - float(d) / 2, 4)) for p, d in pairs]

    result.latency_ms = (time.perf_counter() - started) * 1000

    return result
