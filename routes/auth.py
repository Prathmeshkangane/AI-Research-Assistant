
from flask import (
    Blueprint,
    request,
    session,
    redirect,
    flash,
    render_template,
)

from sqlalchemy.exc import IntegrityError

from models import db
from models.user import User

from extensions import limiter

import bcrypt


auth_bp = Blueprint("auth", __name__)

MIN_PASSWORD_LENGTH = 8


@auth_bp.route("/register", methods=["GET", "POST"])
@limiter.limit(
    "5 per hour",
    methods=["POST"],
    error_message="Too many registration attempts. Please try again later.",
)
def register():

    if request.method == "GET":
        return render_template("register.html")

    username = request.form.get(
        "username", ""
    ).strip()

    email = request.form.get(
        "email", ""
    ).strip().lower()

    password = request.form.get(
        "password", ""
    )

    if not username or not email or not password:
        flash("All fields are required")
        return redirect("/register")

    if len(username) > 100 or len(email) > 120:
        flash("Username or email is too long")
        return redirect("/register")

    if len(password) < MIN_PASSWORD_LENGTH:
        flash(
            f"Password must be at least "
            f"{MIN_PASSWORD_LENGTH} characters"
        )
        return redirect("/register")

    existing_user = User.query.filter(
        (User.email == email)
        | (User.username == username)
    ).first()

    if existing_user:
        flash("Username or email already registered")
        return redirect("/register")

    hashed_password = bcrypt.hashpw(
        password.encode("utf-8"),
        bcrypt.gensalt()
    ).decode("utf-8")

    user = User(
        username=username,
        email=email,
        password_hash=hashed_password
    )

    db.session.add(user)

    try:
        db.session.commit()

    except IntegrityError:
        db.session.rollback()

        flash("Username or email already registered")
        return redirect("/register")

    flash("Registration successful — please sign in.")

    return redirect("/login")


@auth_bp.route("/login", methods=["GET", "POST"])
@limiter.limit(
    "5 per 15 minutes",
    methods=["POST"],
    error_message="Too many login attempts. Please try again later.",
)
def login():

    if request.method == "GET":
        return render_template("login.html")

    email = request.form.get(
        "email", ""
    ).strip().lower()

    password = request.form.get(
        "password", ""
    )

    user = User.query.filter_by(
        email=email
    ).first()

    valid_password = False

    if user:
        try:
            valid_password = bcrypt.checkpw(
                password.encode("utf-8"),
                user.password_hash.encode("utf-8")
            )
        except (ValueError, TypeError):
            valid_password = False

    if not valid_password:
        flash("Invalid email or password")
        return redirect("/login")

    # Clear old session data before establishing
    # the authenticated session.
    session.clear()

    session.permanent = True

    session["user_id"] = user.id
    session["username"] = user.username

    return redirect("/dashboard")


@auth_bp.route("/logout", methods=["POST"])
def logout():

    session.clear()

    flash("You have been logged out.")

    return redirect("/login")
