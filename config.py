
import os
import secrets
from urllib.parse import quote_plus

from dotenv import load_dotenv

load_dotenv(override=False)


def _database_uri():

    url = os.getenv("DATABASE_URL")

    if url:
        return url

    user = os.getenv("DB_USER", "root")
    password = quote_plus(
        os.getenv("DB_PASSWORD", "")
    )
    host = os.getenv("DB_HOST", "localhost")
    port = os.getenv("DB_PORT", "3306")
    name = os.getenv(
        "DB_NAME",
        "research_assistant"
    )

    ssl_ca = os.getenv("DB_SSL_CA")

    uri = (
        f"mysql+pymysql://{user}:{password}"
        f"@{host}:{port}/{name}"
    )

    if ssl_ca:
        uri += f"?ssl_ca={ssl_ca}"

    return uri


class Config:

    SECRET_KEY = (
        os.getenv("SECRET_KEY")
        or secrets.token_hex(32)
    )

    GEMINI_API_KEY = os.getenv("GEMINI_API_KEY")

    SQLALCHEMY_DATABASE_URI = _database_uri()

    SQLALCHEMY_TRACK_MODIFICATIONS = False

    SQLALCHEMY_ENGINE_OPTIONS = {
        "pool_pre_ping": True,
        "pool_recycle": 1800,
    }

    # Session security
    SESSION_COOKIE_HTTPONLY = True
    SESSION_COOKIE_SAMESITE = "Lax"

    SESSION_COOKIE_SECURE = (
        os.getenv("COOKIE_SECURE", "0") == "1"
    )

    PERMANENT_SESSION_LIFETIME = 3600

    SESSION_REFRESH_EACH_REQUEST = False

    # CSRF protection
    WTF_CSRF_ENABLED = True
    WTF_CSRF_TIME_LIMIT = 3600

    # Request limits
    MAX_CONTENT_LENGTH = 2 * 1024 * 1024

    # Rate limit responses
    RATELIMIT_HEADERS_ENABLED = True
