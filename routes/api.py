"""
JSON API (Phase 5).  The HTML pages keep working unchanged; these endpoints
expose the same services to scripts and the front end.

  GET  /api/status                 system / index status (never fails)
  GET  /api/search                 q, k, backend, year_min, year_max, category
  GET  /api/papers/<id>            one paper's metadata
  POST /api/papers/<id>/ask        grounded Q&A about ONE paper (login required)
  POST /api/research               LangGraph research report (login required)
  GET  /api/compare                paper1, paper2 (login required)

POST endpoints are CSRF-protected like the rest of the app: send the token
in an ``X-CSRFToken`` header (the pages embed it).  Documented in docs/API.md.
"""

import logging
import time

from flask import Blueprint, jsonify, request, session

from extensions import limiter
from models import db
from models.paper import Paper

log = logging.getLogger(__name__)

api_bp = Blueprint("api", __name__, url_prefix="/api")

MAX_QUESTION = 1000


def error(message, status):
    return jsonify({"error": message}), status


def paper_json(paper, score=None):
    data = {
        "id": paper.id,
        "title": " ".join((paper.title or "").split()),
        "authors": paper.authors,
        "categories": paper.categories,
        "update_date": str(paper.update_date) if paper.update_date else None,
        "abstract": " ".join((paper.abstract or "").split()),
        "url": f"https://arxiv.org/abs/{paper.id}",
    }

    if score is not None:
        data["score"] = score

    return data


def _int_arg(name, default=None, low=None, high=None):
    raw = request.args.get(name)

    if raw in (None, ""):
        return default

    try:
        value = int(raw)
    except ValueError:
        raise ValueError(f"{name} must be an integer")

    if (low is not None and value < low) or (high is not None and value > high):
        raise ValueError(f"{name} must be between {low} and {high}")

    return value


@api_bp.route("/status")
def status():
    """Counts and backends.  Each section fails independently."""

    out = {"vector_backend": None, "mysql": None, "faiss": None, "qdrant": None, "gpu": None}

    try:
        out["mysql"] = {"papers": Paper.query.count()}
    except Exception as exc:
        out["mysql"] = {"error": type(exc).__name__}

    try:
        from services import qdrant_retrieval, semantic_search as ss

        out["vector_backend"] = "qdrant" if qdrant_retrieval.use_qdrant() else "faiss"
        out["faiss"] = {"vectors": getattr(ss.index, "ntotal", None), "dimension": getattr(ss.index, "d", None), "model": ss.EMBED_MODEL}
    except Exception as exc:
        out["faiss"] = {"error": type(exc).__name__}

    try:
        from services import vector_store as vs

        store = vs.get_store()
        health = store.health()

        if health["available"]:
            out["qdrant"] = {
                "available": True,
                "papers": store.count(store.settings.papers_collection),
            }
            try:
                out["qdrant"]["chunks"] = store.count(store.settings.chunks_collection)
            except Exception:
                out["qdrant"]["chunks"] = None
        else:
            out["qdrant"] = {"available": False}
    except Exception as exc:
        out["qdrant"] = {"available": False, "error": type(exc).__name__}

    try:
        from services.index_status import index_status

        out["index"] = index_status()
    except Exception as exc:
        out["index"] = {"error": type(exc).__name__}

    try:
        from services.embedding_service import gpu_info

        out["gpu"] = gpu_info()
    except Exception:
        pass

    return jsonify(out)


@api_bp.route("/search")
def search():
    from services import vector_store as vs
    from services.search_service import search_papers

    query = request.args.get("q", "").strip()

    if not query:
        return error("q is required", 400)

    if len(query) > MAX_QUESTION:
        return error("q is too long", 400)

    try:
        top_k = _int_arg("k", 10, 1, 50)
        year_min = _int_arg("year_min", None, 1991, 2100)
        year_max = _int_arg("year_max", None, 1991, 2100)
    except ValueError as exc:
        return error(str(exc), 400)

    backend = request.args.get("backend") or None

    if backend and backend.lower() not in ("faiss", "qdrant"):
        return error("backend must be faiss or qdrant", 400)

    category = request.args.getlist("category")
    filters = vs.SearchFilters(
        categories=category or None, year_min=year_min, year_max=year_max
    )

    result = search_papers(query, top_k=top_k, backend=backend, filters=filters)

    return jsonify({
        "query": query,
        "backend": result.backend,
        "fallback": result.fallback,
        "latency_ms": round(result.latency_ms, 1),
        "count": len(result.hits),
        "results": [paper_json(h.paper, h.score) for h in result.hits],
    })


@api_bp.route("/papers/<paper_id>")
def paper(paper_id):
    return jsonify(paper_json(Paper.query.get_or_404(paper_id)))


@api_bp.route("/papers/<paper_id>/ask", methods=["POST"])
@limiter.limit("20 per hour", error_message="Too many questions. Please try again later.")
def ask_about_paper(paper_id):
    """Grounded Q&A about one paper (replaces the removed generic /api/ask)."""

    if "user_id" not in session:
        return error("login required", 401)

    from routes.paper_qa import run_and_store

    paper = Paper.query.get_or_404(paper_id)
    body = request.get_json(silent=True) or {}
    question = str(body.get("question", "")).strip()

    if not question:
        return error("question is required", 400)

    if len(question) > MAX_QUESTION:
        return error(f"question cannot exceed {MAX_QUESTION} characters", 400)

    try:
        result, _ = run_and_store(paper, question, session["user_id"])
    except Exception:
        log.exception("api paper ask failed")
        return error("Something went wrong while processing your question.", 500)

    return jsonify({
        "paper_id": paper_id,
        "status": result.status,
        "reason": result.reason,
        "answer": result.answer,
        "message": result.message,
        "mode": result.mode,
        "citations": result.citations,
        "warnings": result.warnings,
        "timings_ms": result.timings_ms,
    })


@api_bp.route("/research", methods=["POST"])
@limiter.limit("5 per hour", error_message="Research requests are limited to 5 per hour.")
def research():
    if "user_id" not in session:
        return error("login required", 401)

    from services.research_agent import run_research

    body = request.get_json(silent=True) or {}

    try:
        result = run_research(body.get("question", ""), filters=body.get("filters"))
    except ValueError as exc:
        return error(str(exc), 400)
    except Exception:
        log.exception("api/research failed")
        return error("The research agent failed unexpectedly.", 500)

    log_research(result)

    return jsonify(result)


def log_research(result):
    """Optional MLflow request logging (MLFLOW_LOG_REQUESTS=1)."""

    from services import experiment_tracking as et

    et.log_app_request(
        "research",
        {"n_papers": len(result["papers"]), "degraded": result["degraded"]},
        {"total_ms": result["total_ms"],
         "verification_rate": (result["verification"] or {}).get("rate"),
         "citations_invalid": len(result["citation_check"].get("invalid_removed", []))},
    )


@api_bp.route("/compare")
def compare():
    if "user_id" not in session:
        return error("login required", 401)

    from services.compare_service import compare_papers

    one, two = request.args.get("paper1"), request.args.get("paper2")

    if not one or not two:
        return error("paper1 and paper2 are required", 400)

    first, second = Paper.query.get_or_404(one), Paper.query.get_or_404(two)

    started = time.perf_counter()

    return jsonify({
        "paper1": paper_json(first),
        "paper2": paper_json(second),
        "comparison": compare_papers(first, second),
        "latency_ms": round((time.perf_counter() - started) * 1000, 1),
    })
