from datetime import datetime, timedelta

from flask import Blueprint, render_template, request, session
from models import db
from models.paper import Paper
from models.saved_paper import SavedPaper
from models.search_history import SearchHistory
from services.faiss_recommendation import get_similar_papers_faiss
from services.search_pipeline import run_search
from services import citation_service, telemetry
from flask import current_app
from services.fulltext_service import schedule_paper_indexing
import logging

log = logging.getLogger(__name__)

search_bp = Blueprint("search", __name__)

# Same query by the same user within this window is one history entry (page refreshes).
HISTORY_DEDUPE = timedelta(minutes=10)


def record_search(user_id, query, outcome):
    """Save a search to MySQL.  Never lets a history problem break the search page."""

    try:
        last = SearchHistory.query.filter_by(user_id=user_id).order_by(
            SearchHistory.created_at.desc()
        ).first()

        if last and last.query_text == query and datetime.utcnow() - last.created_at < HISTORY_DEDUPE:
            return

        db.session.add(SearchHistory(
            user_id=user_id,
            query_text=query[:600],
            used_query=outcome.used_query[:600] if outcome.rewritten else None,
            result_count=len(outcome.hits),
            backend=outcome.backend,
            rewritten=outcome.rewritten,
            low_confidence=outcome.low_confidence,
            latency_ms=outcome.timings_ms.get("total"),
        ))
        db.session.commit()
    except Exception:
        db.session.rollback()
        log.exception("Could not save search history")


@search_bp.route("/search")
def search():

    query = request.args.get("q", "").strip()

    papers = []
    outcome = None
    saved_ids = set()

    if query:

        outcome = run_search(
            query,
            top_k=20
        )

        papers = outcome.papers

        if "user_id" in session:
            record_search(session["user_id"], query, outcome)

        telemetry.record_event(
            "search",
            params={"backend": outcome.backend, "rewritten": outcome.rewritten,
                    "rewrite_method": outcome.rewrite_method, "reranked": outcome.rerank.get("used", False)},
            metrics={"results": len(papers), "best_score": outcome.best_score,
                     **{f"stage.{k}_ms": v for k, v in outcome.timings_ms.items()}},
        )

    if papers and "user_id" in session:
        saved_ids = {
            row.paper_id for row in SavedPaper.query.filter(
                SavedPaper.user_id == session["user_id"],
                SavedPaper.paper_id.in_([p.id for p in papers]),
            ).all()
        }

    return render_template(
        "search.html",
        papers=papers,
        query=query,
        outcome=outcome,
        saved_ids=saved_ids,
    )

@search_bp.route("/paper/<paper_id>")
def paper_detail(paper_id):

    paper = Paper.query.get_or_404(paper_id)

    # Start full-text indexing in the background.
    # The paper detail page does not wait for the PDF.
    schedule_paper_indexing(
        current_app._get_current_object(),
        paper_id,
    )

    recommendations = get_similar_papers_faiss(
        paper,
        top_k=5
    )

    is_saved = False
    note = None

    if "user_id" in session:
        is_saved = SavedPaper.query.filter_by(
            user_id=session["user_id"],
            paper_id=paper_id
        ).first() is not None

        if is_saved:
            from models.reading_note import ReadingNote

            row = ReadingNote.query.filter_by(user_id=session["user_id"], paper_id=paper_id).first()
            note = row.note if row else None

    citations = {fmt: citation_service.format_citation(paper, fmt) for fmt in ("bibtex", "apa", "plain")}

    return render_template(
        "paper_detail.html",
        paper=paper,
        recommendations=recommendations,
        is_saved=is_saved,
        citations=citations,
        note=note,
    )
