from datetime import datetime

from models import db


class SearchHistory(db.Model):
    """One search a logged-in user ran (new table; created by db.create_all())."""

    __tablename__ = "search_history"

    id = db.Column(db.Integer, primary_key=True)

    user_id = db.Column(db.Integer, db.ForeignKey("users.id"), nullable=False, index=True)

    # NOT called "query": that name would shadow Flask-SQLAlchemy's Model.query.
    query_text = db.Column(db.String(600), nullable=False)
    used_query = db.Column(db.String(600))          # the rewritten query, when one was used
    result_count = db.Column(db.Integer, nullable=False, default=0)
    backend = db.Column(db.String(20))
    rewritten = db.Column(db.Boolean, nullable=False, default=False)
    low_confidence = db.Column(db.Boolean, nullable=False, default=False)
    latency_ms = db.Column(db.Float)

    created_at = db.Column(db.DateTime, default=datetime.utcnow, nullable=False, index=True)
