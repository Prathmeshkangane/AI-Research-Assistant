from models.user import User
from models.saved_paper import SavedPaper
from flask import (
    Blueprint,
    render_template,
    session,
    redirect,
    abort,
    flash,
)

import json

from models import db
from models.chat_history import ChatHistory
from models.paper import Paper
from models.paper_qa import PaperQA
from models.reading_note import ReadingNote
from models.search_history import SearchHistory

from extensions import limiter


history_bp = Blueprint("history", __name__)

LIST_LIMIT = 200


def require_login():
    return "user_id" in session


@history_bp.route("/history")
def history():

    if not require_login():
        return redirect("/login")

    uid = session["user_id"]

    searches = SearchHistory.query.filter_by(user_id=uid).order_by(
        SearchHistory.created_at.desc()
    ).limit(LIST_LIMIT).all()

    qa_rows = PaperQA.query.filter_by(user_id=uid).order_by(
        PaperQA.created_at.desc()
    ).limit(LIST_LIMIT).all()

    titles = {
        p.id: p.title for p in Paper.query.filter(
            Paper.id.in_({r.paper_id for r in qa_rows})
        ).all()
    } if qa_rows else {}

    for row in qa_rows:
        row.paper_title = titles.get(row.paper_id, row.paper_id)

        try:
            row.citation_list = json.loads(row.citations or "[]")
        except ValueError:
            row.citation_list = []

    # Legacy "Ask AI" conversations stay readable (the feature itself was removed).
    chats = ChatHistory.query.filter_by(
        user_id=uid
    ).order_by(
        ChatHistory.created_at.desc()
    ).limit(LIST_LIMIT).all()

    return render_template(
        "history.html",
        searches=searches,
        qa_rows=qa_rows,
        chats=chats,
    )


def _delete_own(model, row_id, message):

    if not require_login():
        return redirect("/login")

    row = model.query.filter_by(id=row_id, user_id=session["user_id"]).first()

    if not row:
        abort(404)

    db.session.delete(row)
    db.session.commit()

    flash(message)

    return redirect("/history")


@history_bp.route(
    "/history/delete/<int:chat_id>",
    methods=["POST"]
)
def delete_chat(chat_id):

    return _delete_own(ChatHistory, chat_id, "Chat deleted successfully.")


@history_bp.route("/history/search/delete/<int:row_id>", methods=["POST"])
def delete_search(row_id):

    return _delete_own(SearchHistory, row_id, "Search removed.")


@history_bp.route("/history/paper-qa/delete/<int:row_id>", methods=["POST"])
def delete_paper_qa(row_id):

    return _delete_own(PaperQA, row_id, "Question removed.")


@history_bp.route(
    "/history/delete-all",
    methods=["POST"]
)
@limiter.limit("5 per hour")
def delete_all_history():

    if not require_login():
        return redirect("/login")

    for model in (ChatHistory, SearchHistory, PaperQA):
        model.query.filter_by(
            user_id=session["user_id"]
        ).delete(synchronize_session=False)

    db.session.commit()

    flash("Your history has been deleted.")

    return redirect("/history")


@history_bp.route(
    "/account/delete",
    methods=["POST"]
)
def delete_account():

    if "user_id" not in session:
        return redirect("/login")

    user_id = session["user_id"]

    try:
        # Child rows first: they hold foreign keys to the user.
        for model in (ReadingNote, PaperQA, SearchHistory, SavedPaper, ChatHistory):
            model.query.filter_by(
                user_id=user_id
            ).delete(synchronize_session=False)

        user = db.session.get(User, user_id)

        if user:
            db.session.delete(user)

        db.session.commit()

        session.clear()

        flash("Your account and associated data have been deleted.")

        return redirect("/")

    except Exception:

        db.session.rollback()

        import logging

        logging.getLogger(__name__).exception(
            "Account deletion failed"
        )

        flash("Unable to delete your account. Please try again.")

        return redirect("/history")
