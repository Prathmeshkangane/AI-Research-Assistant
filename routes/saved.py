
from flask import (
    Blueprint,
    session,
    redirect,
    abort,
    flash,
)

from sqlalchemy.exc import IntegrityError

from models import db
from models.paper import Paper
from models.saved_paper import SavedPaper


saved_bp = Blueprint("saved", __name__)


@saved_bp.route(
    "/save/<paper_id>",
    methods=["POST"]
)
def save_paper(paper_id):

    if "user_id" not in session:
        return redirect("/login")

    Paper.query.get_or_404(paper_id)

    existing = SavedPaper.query.filter_by(
        user_id=session["user_id"],
        paper_id=paper_id
    ).first()

    if not existing:

        saved = SavedPaper(
            user_id=session["user_id"],
            paper_id=paper_id
        )

        db.session.add(saved)

        try:
            db.session.commit()

        except IntegrityError:
            # Saved twice at the same moment (unique constraint): already saved, nothing to do.
            db.session.rollback()

        except Exception:
            db.session.rollback()
            raise

    flash("Paper saved successfully.")

    return redirect(f"/paper/{paper_id}")


@saved_bp.route(
    "/unsave/<paper_id>",
    methods=["POST"]
)
def unsave_paper(paper_id):

    if "user_id" not in session:
        return redirect("/login")

    saved = SavedPaper.query.filter_by(
        user_id=session["user_id"],
        paper_id=paper_id
    ).first()

    if saved:

        db.session.delete(saved)
        db.session.commit()

    flash("Paper removed from saved papers.")

    return redirect("/saved-papers")
