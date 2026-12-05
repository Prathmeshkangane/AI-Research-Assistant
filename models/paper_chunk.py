
from datetime import datetime

from models import db


class PaperChunk(db.Model):
    __tablename__ = "paper_chunks"

    id = db.Column(
        db.BigInteger,
        primary_key=True,
        autoincrement=True,
    )

    paper_id = db.Column(
        db.String(50),
        db.ForeignKey("papers.id", ondelete="CASCADE"),
        nullable=False,
        index=True,
    )

    chunk_index = db.Column(
        db.Integer,
        nullable=False,
    )

    page_number = db.Column(
        db.Integer,
        nullable=False,
    )

    content = db.Column(
        db.Text,
        nullable=False,
    )

    created_at = db.Column(
        db.DateTime,
        default=datetime.utcnow,
        nullable=False,
    )

    __table_args__ = (
        db.UniqueConstraint(
            "paper_id",
            "chunk_index",
            name="uq_paper_chunk",
        ),
    )


class PaperIndexStatus(db.Model):
    __tablename__ = "paper_index_status"

    paper_id = db.Column(
        db.String(50),
        db.ForeignKey("papers.id", ondelete="CASCADE"),
        primary_key=True,
    )

    status = db.Column(
        db.String(20),
        nullable=False,
        default="pending",
    )

    error = db.Column(db.Text)

    indexed_at = db.Column(db.DateTime)

    updated_at = db.Column(
        db.DateTime,
        default=datetime.utcnow,
        onupdate=datetime.utcnow,
        nullable=False,
    )
