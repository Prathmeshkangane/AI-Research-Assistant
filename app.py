import os
import logging

from flask import Flask, render_template, session
from sqlalchemy import text

from config import Config
from models import db

from models.user import User
from models.paper import Paper
from models.chat_history import ChatHistory
from models.saved_paper import SavedPaper
from models.search_history import SearchHistory
from models.paper_qa import PaperQA
from models.reading_note import ReadingNote

from routes.auth import auth_bp
from routes.search import search_bp
from routes.paper_qa import paper_qa_bp
from routes.notes import notes_bp
from routes.history import history_bp
from routes.saved import saved_bp
from routes.saved_papers import saved_papers_bp
from routes.compare import compare_bp
from routes.summarize import summarize_bp
from routes.api import api_bp
from routes.research import research_bp
from models.paper_chunk import PaperChunk, PaperIndexStatus

from services.observability import (
    configure_logging,
    register_request_logging,
)

from extensions import csrf, limiter


# Configure application logging.
configure_logging()

app = Flask(__name__)

app.config.from_object(Config)


# Security extensions.
csrf.init_app(app)
limiter.init_app(app)


# Initialize database.
db.init_app(app)


# Register request-level observability.
register_request_logging(app)


# Register existing blueprints.
app.register_blueprint(auth_bp)
app.register_blueprint(search_bp)
app.register_blueprint(paper_qa_bp)
app.register_blueprint(notes_bp)
app.register_blueprint(history_bp)
app.register_blueprint(saved_bp)
app.register_blueprint(saved_papers_bp)
app.register_blueprint(compare_bp)
app.register_blueprint(summarize_bp)
app.register_blueprint(api_bp)
app.register_blueprint(research_bp)


# Database initialization.
with app.app_context():
    db.create_all()

    # Warn (never fail) when MySQL and the single FAISS index disagree.
    from services.index_status import log_index_status

    log_index_status()


# 404 handler.
@app.errorhandler(404)
def not_found(error):

    return render_template(
        "error.html",
        code=404,
        title="Page not found",
        message="That page or paper does not exist.",
    ), 404


# 500 handler.
@app.errorhandler(500)
def server_error(error):

    logging.getLogger(__name__).exception(
        "Unhandled application error"
    )

    return render_template(
        "error.html",
        code=500,
        title="Something went wrong",
        message="The error has been logged. Please try again.",
    ), 500


# Home.
@app.route("/")
def home():

    return render_template("register.html")


# Login page.
@app.route("/login")
def login_page():

    return render_template("login.html")


# Liveness check.
@app.route("/healthz")
def healthz():

    return {
        "status": "ok"
    }, 200


# Readiness check.
@app.route("/readyz")
def readyz():

    try:

        db.session.execute(
            text("SELECT 1")
        )

        return {
            "status": "ready",
            "database": "connected",
        }, 200

    except Exception:

        logging.getLogger(__name__).exception(
            "Database readiness check failed"
        )

        db.session.rollback()

        return {
            "status": "not_ready",
            "database": "unavailable",
        }, 503


# Dashboard.
@app.route("/dashboard")
def dashboard():

    if "user_id" not in session:
        return "Please login first", 401

    paper_count = Paper.query.count()

    saved_count = SavedPaper.query.filter_by(
        user_id=session["user_id"]
    ).count()

    return render_template(
        "dashboard.html",
        username=session["username"],
        paper_count=paper_count,
        saved_count=saved_count,
    )


if __name__ == "__main__":

    app.run(
        host="0.0.0.0",
        port=int(os.getenv("PORT", 5000)),
        debug=os.getenv("FLASK_DEBUG") == "1",
    )