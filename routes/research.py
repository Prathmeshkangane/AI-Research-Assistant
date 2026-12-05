"""Research-agent page: ask a multi-step question, get a cited report."""

import logging
import os

from flask import Blueprint, flash, redirect, render_template, request, session

from extensions import limiter
from models import db
from models.chat_history import ChatHistory

log = logging.getLogger(__name__)

research_bp = Blueprint("research", __name__)


@research_bp.route("/research", methods=["GET", "POST"])
@limiter.limit(
    lambda: os.getenv("RESEARCH_RATE_LIMIT", "5 per hour"),
    methods=["POST"],
    error_message="Research requests are limited to 5 per hour.",
)
def research():
    if "user_id" not in session:
        return redirect("/login")

    question, result = "", None

    if request.method == "POST":
        from services.research_agent import run_research

        question = request.form.get("question", "").strip()

        filters = {}

        for key in ("year_min", "year_max"):
            value = request.form.get(key, "").strip()

            if value:
                filters[key] = value

        category = request.form.get("category", "").strip()

        if category:
            filters["categories"] = [category]

        try:
            result = run_research(question, filters=filters)
        except ValueError as exc:
            flash(str(exc))
        except Exception:
            log.exception("Research route failed")
            flash("The research agent failed unexpectedly. Please try again.")

        if result and result["papers"]:
            try:
                db.session.add(
                    ChatHistory(
                        user_id=session["user_id"],
                        question=f"[Research] {question}",
                        answer=result["report"],
                    )
                )
                db.session.commit()
            except Exception:
                db.session.rollback()

            from routes.api import log_research

            log_research(result)

    return render_template("research.html", question=question, result=result)