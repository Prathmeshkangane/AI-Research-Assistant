
from flask import (
    Blueprint,
    render_template,
    request,
    session,
    flash,
)

from models.chat_history import ChatHistory
from models import db

from services.rag_service import (
    answer_question,
    NOT_A_REAL_ANSWER,
)

from extensions import limiter


ask_bp = Blueprint("ask", __name__)


@ask_bp.route("/ask", methods=["GET", "POST"])
@limiter.limit(
    "20 per hour",
    methods=["POST"],
    error_message="Too many AI requests. Please try again later.",
)
def ask():

    answer = None
    papers = []
    question = ""

    if request.method == "POST":

        question = request.form.get(
            "question", ""
        ).strip()

        if len(question) > 1000:
            flash("Question cannot exceed 1000 characters")

        elif question:

            try:
                answer, papers = answer_question(
                    question
                )

                if (
                    "user_id" in session
                    and answer
                    and answer not in NOT_A_REAL_ANSWER
                ):

                    chat = ChatHistory(
                        user_id=session["user_id"],
                        question=question,
                        answer=answer,
                    )

                    db.session.add(chat)
                    db.session.commit()

            except Exception:

                db.session.rollback()

                import logging

                logging.getLogger(__name__).exception(
                    "Ask route failed"
                )

                answer = (
                    "Something went wrong while processing "
                    "your question. Please try again."
                )

    return render_template(
        "ask.html",
        question=question,
        answer=answer,
        papers=papers,
    )
