"""
Reading notes on saved papers and citation / BibTeX export.

  POST /paper/<id>/note               save or clear my note (the paper must be saved)
  GET  /paper/<id>/cite?format=...    bibtex | apa | plain  (text/plain)
  GET  /saved-papers/export.bib       BibTeX for my whole library (download)
"""

from flask import Blueprint, Response, abort, flash, redirect, request, session

from extensions import limiter
from models import db
from models.paper import Paper
from models.reading_note import ReadingNote
from models.saved_paper import SavedPaper
from services import citation_service

notes_bp = Blueprint("notes", __name__)

MAX_NOTE_CHARS = 5000


def _safe_next(default):
    """Only same-site paths: blocks open redirects such as //evil.example."""

    target = request.form.get("next", "")

    if target.startswith("/") and not target.startswith("//") and "\\" not in target:
        return target

    return default


@notes_bp.route("/paper/<paper_id>/note", methods=["POST"])
@limiter.limit("60 per hour", error_message="Too many note edits. Please try again later.")
def save_note(paper_id):

    if "user_id" not in session:
        return redirect("/login")

    Paper.query.get_or_404(paper_id)

    back = _safe_next(f"/paper/{paper_id}")

    saved = SavedPaper.query.filter_by(user_id=session["user_id"], paper_id=paper_id).first()

    if not saved:
        flash("Save the paper to your library first, then you can add notes.")
        return redirect(back)

    text = request.form.get("note", "").replace("\r\n", "\n").strip()[:MAX_NOTE_CHARS]

    existing = ReadingNote.query.filter_by(user_id=session["user_id"], paper_id=paper_id).first()

    if not text:
        if existing:
            db.session.delete(existing)
            db.session.commit()
            flash("Note removed.")
        return redirect(back)

    if existing:
        existing.note = text
    else:
        db.session.add(ReadingNote(user_id=session["user_id"], paper_id=paper_id, note=text))

    db.session.commit()
    flash("Note saved.")

    return redirect(back)


@notes_bp.route("/paper/<paper_id>/cite")
def cite(paper_id):

    paper = Paper.query.get_or_404(paper_id)
    fmt = request.args.get("format", "bibtex").lower()

    try:
        text = citation_service.format_citation(paper, fmt)
    except ValueError as exc:
        abort(400, str(exc))

    return Response(text + "\n", mimetype="text/plain; charset=utf-8")


@notes_bp.route("/saved-papers/export.bib")
def export_library():

    if "user_id" not in session:
        return redirect("/login")

    ids = [s.paper_id for s in SavedPaper.query.filter_by(user_id=session["user_id"]).all()]
    papers = Paper.query.filter(Paper.id.in_(ids)).order_by(Paper.id).all() if ids else []

    body = "\n\n".join(citation_service.to_bibtex(p) for p in papers) + ("\n" if papers else "")

    return Response(
        body,
        mimetype="text/plain; charset=utf-8",
        headers={"Content-Disposition": 'attachment; filename="library.bib"'},
    )
