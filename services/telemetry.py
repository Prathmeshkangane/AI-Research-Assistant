"""
Stage timing + request telemetry.

    timer = StageTimer()
    with timer.stage("retrieve"):
        ...
    record_event("paper_qa", params={...}, metrics={...}, timer=timer)

Every event is written as one JSON log line (logger ``telemetry``).  When
``MLFLOW_LOG_REQUESTS=1`` it is also logged to the MLflow experiment
``app-runtime`` (see services/experiment_tracking.py).  Never raises.
"""

from __future__ import annotations

import json
import logging
import time
from contextlib import contextmanager

log = logging.getLogger("telemetry")


class StageTimer:
    def __init__(self):
        self.ms = {}
        self._start = time.perf_counter()

    @contextmanager
    def stage(self, name):
        started = time.perf_counter()

        try:
            yield
        finally:
            self.ms[name] = self.ms.get(name, 0.0) + (time.perf_counter() - started) * 1000

    @property
    def total_ms(self):
        return (time.perf_counter() - self._start) * 1000

    def as_dict(self):
        return {**{k: round(v, 1) for k, v in self.ms.items()}, "total": round(self.total_ms, 1)}


def record_event(kind, params=None, metrics=None, timer=None):
    params = dict(params or {})
    metrics = dict(metrics or {})

    if timer is not None:
        metrics.update({f"stage.{k}_ms": v for k, v in timer.as_dict().items()})

    try:
        log.info(json.dumps({"event": kind, "params": params, "metrics": metrics}, default=str))
    except Exception:
        pass

    try:
        from services import experiment_tracking

        experiment_tracking.log_app_request(kind, params, metrics)
    except Exception:
        log.debug("telemetry: MLflow logging skipped", exc_info=True)
