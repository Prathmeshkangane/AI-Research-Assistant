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

from models import db
from models.chat_history import ChatHistory

from extensions import limiter


history_bp = Blueprint("history", __name__)


def require_login():
    return "user_id" in session


@history_bp.route("/history")
def history():

    if not require_login():
        return redirect("/login")

    chats = ChatHistory.query.filter_by(
        user_id=session["user_id"]
    ).order_by(
        ChatHistory.created_at.desc()
    ).all()

    return render_template(
        "history.html",
        chats=chats
    )


@history_bp.route(
    "/history/delete/<int:chat_id>",
    methods=["POST"]
)
def delete_chat(chat_id):

    if not require_login():
        return redirect("/login")

    chat = ChatHistory.query.filter_by(
        id=chat_id,
        user_id=session["user_id"]
    ).first()

    if not chat:
        abort(404)

    db.session.delete(chat)
    db.session.commit()

    flash("Chat deleted successfully.")

    return redirect("/history")


@history_bp.route(
    "/history/delete-all",
    methods=["POST"]
)
@limiter.limit("5 per hour")
def delete_all_history():

    if not require_login():
        return redirect("/login")

    ChatHistory.query.filter_by(
        user_id=session["user_id"]
    ).delete(synchronize_session=False)

    db.session.commit()

    flash("Your chat history has been deleted.")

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
        SavedPaper.query.filter_by(
            user_id=user_id
        ).delete(synchronize_session=False)

        ChatHistory.query.filter_by(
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
