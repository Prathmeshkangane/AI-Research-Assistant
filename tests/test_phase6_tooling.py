"""Phase 6: benchmark helpers and the stack smoke test against a real HTTP server."""

import os
import subprocess
import sys
import threading

import pytest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "evaluation"))

import benchmark_system as bench   # noqa: E402

from tests.conftest import FakeIndex   # noqa: E402


def test_timed_discards_warmup_and_returns_one_latency_per_item():
    calls = []
    out = bench.timed(lambda x: calls.append(x), list(range(10)), warmup=3)
    assert len(out) == 10 and len(calls) == 13 and all(v >= 0 for v in out)


def test_summary_has_percentiles():
    s = bench.summary([1.0, 2.0, 3.0, 4.0, 100.0])
    assert s["p50"] == 3.0 and s["p95"] >= s["p50"]


def test_rss_and_nvidia_smi_never_raise():
    assert bench.rss_mb() > 0
    assert bench.nvidia_smi() is None or "utilization_pct" in bench.nvidia_smi()


@pytest.fixture()
def live_server(app_ctx):
    from werkzeug.serving import make_server
    server = make_server("127.0.0.1", 0, app_ctx, threaded=True)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    yield f"http://127.0.0.1:{server.server_port}"
    server.shutdown()


def run_smoke(url, expected):
    return subprocess.run([sys.executable, os.path.join(ROOT, "scripts", "smoke_test_stack.py"),
                           "--url", url, "--expected", str(expected)],
                          capture_output=True, text=True, timeout=120)


def test_smoke_script_reports_failures_for_a_stack_that_is_not_35k(live_server):
    FakeIndex.next = ([0.1, 0.2, 0.3], [0, 1, 2])
    result = run_smoke(live_server, 35000)
    assert result.returncode == 1
    assert "PASS  liveness" in result.stdout and "FAIL  /api/status MySQL count" in result.stdout


def test_smoke_script_passes_liveness_status_and_search_when_counts_match(live_server):
    FakeIndex.next = ([0.1, 0.2, 0.3], [0, 1, 2])
    result = run_smoke(live_server, 4)
    # The fake FAISS index has no ntotal and there is no Qdrant here, so those two checks
    # must FAIL honestly; everything that is real passes.
    assert "PASS  liveness /healthz" in result.stdout
    assert "PASS  readiness /readyz" in result.stdout
    assert "PASS  /api/status MySQL count" in result.stdout
    assert "PASS  semantic search" in result.stdout
    assert "FAIL  Qdrant count" in result.stdout and result.returncode == 1
