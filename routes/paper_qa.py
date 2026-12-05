"""
Ask About This Paper: grounded Q&A on one paper (replaces the generic Ask AI page).

  GET/POST /paper/<id>/ask      page with the question form, the answer and this paper's earlier questions
  (JSON)   POST /api/papers/<id>/ask  lives in routes/api.py and uses ``run_and_store``

Login is required (the history is per user).  POST is limited to 20 per hour.
"""

import json
import logging

from flask import Blueprint, flash, redirect, render_template, request, session

from extensions import limiter
from models import db
from models.paper import Paper
from models.paper_qa import PaperQA
from services import telemetry
from services.paper_qa_service import answer_about_paper

log = logging.getLogger(__name__)

paper_qa_bp = Blueprint("paper_qa", __name__)

MAX_QUESTION_STORED = 600
MAX_QUESTION_INPUT = 1000


def run_and_store(paper, question, user_id):
    """Answer, persist (best effort) and record telemetry.  Returns (QAResult, PaperQA | None)."""

    result = answer_about_paper(paper, question)

    row = None

    # Blocked inputs are not stored: they are not questions about the paper.
    if result.reason != "input_blocked":
        try:
            row = PaperQA(
                user_id=user_id,
                paper_id=paper.id,
                question=(question or "").strip()[:MAX_QUESTION_STORED],
                answer=result.shown_text or "",
                status=result.status,
                reason=result.reason,
                mode=result.mode,
                citations=json.dumps(result.citations),
                contexts=json.dumps(result.contexts),
                latency_ms=result.timings_ms.get("total"),
            )
            db.session.add(row)
            db.session.commit()
        except Exception:
            db.session.rollback()
            row = None
            log.exception("Could not save paper Q&A history")

    telemetry.record_event(
        "paper_qa",
        params={"status": result.status, "reason": result.reason, "mode": result.mode},
        metrics={"n_citations": len(result.citations), "n_problems": len(result.problems),
                 "answered": int(result.status == "answered"),
                 "stage.screen_ms": result.timings_ms.get("screen", 0.0),
                 "stage.sources_ms": result.timings_ms.get("sources", 0.0),
                 "stage.generate_ms": result.timings_ms.get("generate", 0.0),
                 "stage.grounding_ms": result.timings_ms.get("grounding", 0.0),
                 "total_ms": result.timings_ms.get("total", 0.0)},
    )

    return result, row


@paper_qa_bp.route("/paper/<paper_id>/ask", methods=["GET", "POST"])
@limiter.limit("20 per hour", methods=["POST"], error_message="Too many questions. Please try again later.")
def ask_about_paper(paper_id):

    if "user_id" not in session:
        return redirect("/login")

    paper = Paper.query.get_or_404(paper_id)

    question, result = "", None

    if request.method == "POST":
        question = request.form.get("question", "").strip()

        if not question:
            flash("Please type a question about this paper.")
        elif len(question) > MAX_QUESTION_INPUT:
            flash(f"Questions are limited to {MAX_QUESTION_INPUT} characters.")
            question = ""
        else:
            try:
                result, _ = run_and_store(paper, question, session["user_id"])
            except Exception:
                log.exception("Paper Q&A failed")
                flash("Something went wrong while answering. Please try again.")

    earlier = PaperQA.query.filter_by(
        user_id=session["user_id"], paper_id=paper_id
    ).order_by(PaperQA.created_at.desc()).limit(10).all()

    for row in earlier:
        try:
            row.citation_list = json.loads(row.citations or "[]")
        except ValueError:
            row.citation_list = []

    return render_template("paper_ask.html", paper=paper, question=question, result=result, earlier=earlier)
