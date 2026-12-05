"""
Optional CrossEncoder reranking with a safe fallback.

Off by default.  Enable with ``RERANK_ENABLED=1``.

    RERANK_MODEL            default cross-encoder/ms-marco-MiniLM-L-6-v2
    RERANK_TOP_N            candidates re-scored (default 20)
    RERANK_TIMEOUT_SECONDS  default 8
    RERANK_COOLDOWN_SECONDS default 300 (after a failure the reranker is skipped for this long)

``rerank(query, hits)`` NEVER raises: on any problem (model missing, error,
timeout, cooldown) it returns the hits in their original order together with
``info["used"] == False`` and the reason, so search keeps working.
"""

from __future__ import annotations

import logging
import os
import threading
import time
from concurrent.futures import ThreadPoolExecutor, TimeoutError as FutureTimeout

log = logging.getLogger(__name__)

DEFAULT_MODEL = "cross-encoder/ms-marco-MiniLM-L-6-v2"

_lock = threading.Lock()
_model = None
_failed_until = 0.0
_executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix="rerank")

# Tests replace this to avoid downloading a model.
_loader = None


def enabled():
    return os.getenv("RERANK_ENABLED", "0").strip().lower() in ("1", "true", "yes", "on")


def reset():
    global _model, _failed_until
    _model, _failed_until = None, 0.0


def _load():
    global _model

    with _lock:
        if _model is None:
            if _loader is not None:
                _model = _loader()
            else:
                from sentence_transformers import CrossEncoder

                _model = CrossEncoder(os.getenv("RERANK_MODEL", DEFAULT_MODEL))

        return _model


def _pair_text(paper):
    return f"{' '.join((paper.title or '').split())}. {' '.join((paper.abstract or '').split())[:1000]}"


def rerank(query, hits, top_n=None):
    """
    ``hits`` = list of objects with ``.paper`` (title, abstract).
    Returns (hits, info).  Only the first ``top_n`` are re-scored; the rest follow in order.
    """

    global _failed_until

    info = {"used": False, "reason": None, "ms": 0.0}

    if not enabled():
        info["reason"] = "disabled"
        return hits, info

    if len(hits) < 2:
        info["reason"] = "too few results"
        return hits, info

    if time.monotonic() < _failed_until:
        info["reason"] = "cooling down after a failure"
        return hits, info

    top_n = top_n or int(os.getenv("RERANK_TOP_N", "20"))
    timeout = float(os.getenv("RERANK_TIMEOUT_SECONDS", "8"))
    head, tail = hits[:top_n], hits[top_n:]

    started = time.perf_counter()

    try:
        model = _load()
        pairs = [(query, _pair_text(h.paper)) for h in head]
        future = _executor.submit(model.predict, pairs)
        scores = [float(s) for s in future.result(timeout=timeout)]

        if len(scores) != len(head):
            raise ValueError("reranker returned the wrong number of scores")

    except FutureTimeout:
        info["reason"] = f"timed out after {timeout:g}s"
    except Exception as exc:
        info["reason"] = f"{type(exc).__name__}: {str(exc)[:120]}"
    else:
        order = sorted(range(len(head)), key=lambda i: scores[i], reverse=True)
        info.update({"used": True, "ms": round((time.perf_counter() - started) * 1000, 1)})

        return [head[i] for i in order] + tail, info

    cooldown = float(os.getenv("RERANK_COOLDOWN_SECONDS", "300"))
    _failed_until = time.monotonic() + cooldown
    log.warning("Reranker skipped (%s); using the original order", info["reason"])
    info["ms"] = round((time.perf_counter() - started) * 1000, 1)

    return hits, info
