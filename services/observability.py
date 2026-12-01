
import json
import logging
import time
import uuid

from flask import g, request


class JSONFormatter(logging.Formatter):
    """Format application logs as structured JSON."""

    def format(self, record):
        data = {
            "timestamp": self.formatTime(record),
            "level": record.levelname,
            "logger": record.name,
            "message": record.getMessage(),
        }

        for field in (
            "request_id",
            "method",
            "path",
            "status_code",
            "duration_ms",
            "model",
            "stage",
            "error_type",
        ):
            value = getattr(record, field, None)
            if value is not None:
                data[field] = value

        if record.exc_info:
            data["exception"] = self.formatException(record.exc_info)

        return json.dumps(data, ensure_ascii=False)


def configure_logging():
    root = logging.getLogger()
    root.setLevel(logging.INFO)

    # Avoid adding duplicate handlers when the app is reloaded.
    if not any(getattr(h, "_research_json_handler", False)
               for h in root.handlers):
        handler = logging.StreamHandler()
        handler.setFormatter(JSONFormatter())
        handler._research_json_handler = True
        root.addHandler(handler)


def register_request_logging(app):
    @app.before_request
    def start_request():
        g.request_id = str(uuid.uuid4())
        g.request_started_at = time.perf_counter()

    @app.after_request
    def finish_request(response):
        request_id = getattr(g, "request_id", None)

        if request_id:
            duration = (
                time.perf_counter() - g.request_started_at
            ) * 1000

            logging.getLogger("request").info(
                "HTTP request completed",
                extra={
                    "request_id": request_id,
                    "method": request.method,
                    "path": request.path,
                    "status_code": response.status_code,
                    "duration_ms": round(duration, 2),
                },
            )

            response.headers["X-Request-ID"] = request_id

        return response
