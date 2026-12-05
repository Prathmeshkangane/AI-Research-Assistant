"""
Thin MLflow wrapper used by the experiment runners and (optionally) the app.

* MLflow is imported lazily, so the web app and the unit tests run without it.
* Metric names are sanitised: MLflow rejects ``@`` so ``Recall@5`` is stored
  as ``recall_at_5``.
* ``RunTracker`` is a no-op when ``enabled=False`` or MLflow is missing, so
  callers never need ``if mlflow:`` branches.

Environment
-----------
MLFLOW_TRACKING_URI   default ``sqlite:///mlflow.db`` (a local file, no server)
                      e.g. ``http://localhost:5001`` when using docker compose
MLFLOW_ARTIFACT_ROOT  optional; only used when an experiment is created
MLFLOW_LOG_REQUESTS   ``1`` = the Flask app logs ask/agent requests to the
                      ``app-runtime`` experiment (default off)
"""

from __future__ import annotations

import hashlib
import logging
import math
import os
import re
import subprocess
from contextlib import contextmanager

log = logging.getLogger(__name__)

DEFAULT_TRACKING_URI = "sqlite:///mlflow.db"

_BAD_CHARS = re.compile(r"[^0-9A-Za-z_.\- :/]")


def tracking_uri():
    return os.getenv("MLFLOW_TRACKING_URI") or DEFAULT_TRACKING_URI


def metric_key(name):
    """``Recall@5`` -> ``recall_at_5``; ``search_ms.p95`` stays as is."""

    text = str(name).replace("@", "_at_")
    text = _BAD_CHARS.sub("_", text)

    return text.strip("_").lower()


def flatten(prefix, mapping, out=None):
    """{"a": {"b": 1}} -> {"a.b": 1} (used for nested latency dicts)."""

    out = {} if out is None else out

    for key, value in (mapping or {}).items():
        full = f"{prefix}.{key}" if prefix else str(key)

        if isinstance(value, dict):
            flatten(full, value, out)
        else:
            out[full] = value

    return out


def clean_metrics(metrics):
    """Sanitise names and drop values MLflow cannot store (None, NaN, text)."""

    cleaned = {}

    for name, value in (metrics or {}).items():
        if isinstance(value, bool) or not isinstance(value, (int, float)):
            continue

        if isinstance(value, float) and (math.isnan(value) or math.isinf(value)):
            continue

        cleaned[metric_key(name)] = float(value)

    return cleaned


def file_sha256(path, length=16):
    digest = hashlib.sha256()

    with open(path, "rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)

    return digest.hexdigest()[:length]


def git_commit():
    try:
        out = subprocess.run(
            ["git", "rev-parse", "--short", "HEAD"],
            capture_output=True, text=True, timeout=5,
        )
        return out.stdout.strip() or None
    except Exception:
        return None


class RunTracker:
    """One MLflow run.  All methods are safe to call when tracking is off."""

    def __init__(self, run=None, mlflow_module=None):
        self.run = run
        self._mlflow = mlflow_module

    @property
    def active(self):
        return self._mlflow is not None

    @property
    def run_id(self):
        return self.run.info.run_id if self.run is not None else None

    def params(self, mapping):
        if not self.active:
            return

        safe = {
            str(k)[:250]: str(v)[:500]
            for k, v in (mapping or {}).items()
            if v is not None
        }

        if safe:
            self._mlflow.log_params(safe)

    def metrics(self, mapping, step=None):
        if not self.active:
            return

        cleaned = clean_metrics(mapping)

        if cleaned:
            self._mlflow.log_metrics(cleaned, step=step)

    def tags(self, mapping):
        if self.active and mapping:
            self._mlflow.set_tags({str(k): str(v) for k, v in mapping.items()})

    def dict(self, payload, artifact_file):
        if self.active:
            self._mlflow.log_dict(payload, artifact_file)

    def text(self, text, artifact_file):
        if self.active:
            self._mlflow.log_text(text, artifact_file)

    def artifact(self, path, artifact_path=None):
        if self.active and os.path.exists(path):
            self._mlflow.log_artifact(path, artifact_path)


@contextmanager
def start_run(experiment, run_name=None, tags=None, enabled=True, uri=None):
    """
    ``with start_run("retrieval", "bge-small / qdrant") as run: run.metrics(...)``

    Yields a ``RunTracker``; never raises because of tracking problems.
    """

    if not enabled:
        yield RunTracker()
        return

    try:
        import mlflow

        mlflow.set_tracking_uri(uri or tracking_uri())
        mlflow.set_experiment(experiment)
        context = mlflow.start_run(run_name=run_name)
    except Exception as exc:
        log.warning("MLflow tracking disabled: %s", exc)
        yield RunTracker()
        return

    with context as run:
        tracker = RunTracker(run, mlflow)
        tracker.tags({"git_commit": git_commit(), **(tags or {})})
        yield tracker


def request_logging_enabled():
    return os.getenv("MLFLOW_LOG_REQUESTS", "0").strip().lower() in ("1", "true", "yes", "on")


def log_app_request(kind, params, metrics):
    """Log one Flask request (ask / research) when MLFLOW_LOG_REQUESTS=1.  Never raises."""

    if not request_logging_enabled():
        return

    try:
        with start_run("app-runtime", run_name=kind, tags={"kind": kind}) as run:
            run.params(params)
            run.metrics(metrics)
    except Exception:
        log.exception("Could not log %s request to MLflow", kind)
