from datetime import datetime

from models import db


class ReadingNote(db.Model):
    """A user's private reading note on a saved paper (new table, one note per user+paper)."""

    __tablename__ = "reading_notes"

    id = db.Column(db.Integer, primary_key=True)

    user_id = db.Column(db.Integer, db.ForeignKey("users.id"), nullable=False, index=True)
    paper_id = db.Column(db.String(50), db.ForeignKey("papers.id"), nullable=False)

    note = db.Column(db.Text, nullable=False)

    created_at = db.Column(db.DateTime, default=datetime.utcnow, nullable=False)
    updated_at = db.Column(db.DateTime, default=datetime.utcnow, onupdate=datetime.utcnow, nullable=False)

    __table_args__ = (
        db.UniqueConstraint("user_id", "paper_id", name="uq_note_user_paper"),
    )
