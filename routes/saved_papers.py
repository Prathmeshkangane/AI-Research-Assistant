from flask import (
    Blueprint,
    render_template,
    session,
    redirect,
)

from models import db
from models.saved_paper import SavedPaper
from models.paper import Paper
from models.reading_note import ReadingNote


saved_papers_bp = Blueprint(
    "saved_papers",
    __name__
)


@saved_papers_bp.route("/saved-papers")
def saved_papers():

    if "user_id" not in session:
        return redirect("/login")

    saved = SavedPaper.query.filter_by(
        user_id=session["user_id"]
    ).all()

    paper_ids = [
        item.paper_id
        for item in saved
    ]

    papers = []
    notes = {}

    if paper_ids:

        paper_map = {
            paper.id: paper
            for paper in Paper.query.filter(
                Paper.id.in_(paper_ids)
            ).all()
        }

        # Preserve the original saved-paper ordering.
        papers = [
            paper_map[paper_id]
            for paper_id in paper_ids
            if paper_id in paper_map
        ]

        notes = {
            note.paper_id: note.note
            for note in ReadingNote.query.filter(
                ReadingNote.user_id == session["user_id"],
                ReadingNote.paper_id.in_(paper_ids),
            ).all()
        }

    return render_template(
        "saved_papers.html",
        papers=papers,
        notes=notes,
    )