"""
Single-index consistency guard (MySQL <-> FAISS ids <-> FAISS vectors).

The web app has ONE active retrieval corpus: every paper in MySQL should have
exactly one vector in ``embeddings/papers.index`` and one id in
``embeddings/paper_ids.pkl``.  ``index_status()`` reports whether that holds
and never raises, so it is safe to call from startup, /api/status and scripts.

Optional ``RAG_EXPECTED_PAPERS`` (e.g. 35000) adds an explicit target.
"""

from __future__ import annotations

import logging
import os

log = logging.getLogger(__name__)


def index_status():
    status = {"mysql_papers": None, "faiss_vectors": None, "faiss_ids": None,
              "expected": None, "consistent": False, "issues": []}

    try:
        from models.paper import Paper

        status["mysql_papers"] = Paper.query.count()
    except Exception as exc:
        status["issues"].append(f"MySQL unavailable: {type(exc).__name__}")

    try:
        from services import semantic_search as ss

        status["faiss_vectors"] = getattr(ss.index, "ntotal", None)
        status["faiss_ids"] = len(ss.paper_ids)
    except Exception as exc:
        status["issues"].append(f"FAISS index unavailable: {type(exc).__name__}")

    raw = os.getenv("RAG_EXPECTED_PAPERS", "").strip()
    status["expected"] = int(raw) if raw.isdigit() else None  #

    m, v, i, e = (status[k] for k in ("mysql_papers", "faiss_vectors", "faiss_ids", "expected"))

    if None not in (v, i) and v != i:
        status["issues"].append(f"FAISS has {v} vectors but paper_ids has {i} ids")

    if None not in (m, i) and m != i:
        status["issues"].append(f"MySQL has {m} papers but the index covers {i}: "
                                "run scripts/check_corpus.py for the exact next step")

    if e is not None:
        for label, value in (("MySQL", m), ("FAISS", i)):
            if value is not None and value != e:
                status["issues"].append(f"{label} has {value} papers, expected {e}")

    status["consistent"] = not status["issues"]

    return status


def log_index_status():
    """Call once at startup; warns, never raises."""

    try:
        status = index_status()

        if status["consistent"]:
            log.info("Index consistent: %s papers", status["mysql_papers"])
        else:
            log.warning("Index consistency problems: %s", "; ".join(status["issues"]))

        return status
    except Exception:
        log.exception("Index status check failed")
        return None