from datetime import datetime

from models import db


class PaperQA(db.Model):
    """One question asked about one paper, with how it was answered (new table)."""

    __tablename__ = "paper_qa"

    id = db.Column(db.Integer, primary_key=True)

    user_id = db.Column(db.Integer, db.ForeignKey("users.id"), nullable=False, index=True)
    paper_id = db.Column(db.String(50), db.ForeignKey("papers.id"), nullable=False, index=True)

    question = db.Column(db.Text, nullable=False)

    # The answer, or the message shown instead of an answer.
    answer = db.Column(db.Text, nullable=False, default="")

    status = db.Column(db.String(20), nullable=False)       # answered | abstained | error
    reason = db.Column(db.String(30))                       # not_in_paper | ungrounded | llm_unavailable ...
    mode = db.Column(db.String(20))                         # abstract | full_text

    citations = db.Column(db.Text)                          # JSON list: source, label, page, quote
    contexts = db.Column(db.Text)                           # JSON list of the texts the model saw (for offline evaluation)

    latency_ms = db.Column(db.Float)

    created_at = db.Column(db.DateTime, default=datetime.utcnow, nullable=False, index=True)
