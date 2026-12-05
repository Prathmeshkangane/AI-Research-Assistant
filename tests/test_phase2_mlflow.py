"""Phase 2: MLflow wrapper and retrieval-experiment helpers."""

import math
import os
import sys

import numpy as np
import pytest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "evaluation"))

import retrieval_experiments as rx          # noqa: E402

from services import experiment_tracking as et   # noqa: E402


@pytest.fixture(autouse=True)
def _isolate_cwd(tmp_path, monkeypatch):
    """MLflow creates ./mlruns or ./*.db in the working directory; keep the repo clean."""
    monkeypatch.chdir(tmp_path)


# ---------------- metric names / cleaning ----------------

def test_metric_keys_are_mlflow_safe():
    assert et.metric_key("Recall@5") == "recall_at_5"
    assert et.metric_key("MRR@10") == "mrr_at_10"
    assert et.metric_key("latency_ms.p95") == "latency_ms.p95"
    assert et.metric_key("NDCG@10") == "ndcg_at_10"


def test_clean_metrics_drops_nan_none_text_and_bools():
    cleaned = et.clean_metrics({"Recall@1": 0.5, "bad": float("nan"), "none": None,
                                "text": "x", "flag": True, "inf": math.inf, "n": 3})
    assert cleaned == {"recall_at_1": 0.5, "n": 3.0}


def test_flatten_nested_latency():
    assert et.flatten("search_ms", {"p50": 1, "p95": {"a": 2}}) == {"search_ms.p50": 1, "search_ms.p95.a": 2}


def test_file_hash_is_stable(tmp_path):
    f = tmp_path / "a.json"
    f.write_text("hello")
    assert et.file_sha256(f) == et.file_sha256(f) and len(et.file_sha256(f)) == 16


# ---------------- tracker against a REAL mlflow store ----------------

mlflow = pytest.importorskip("mlflow")


def test_run_is_logged_with_params_metrics_tags_and_artifact(tmp_path):
    uri = f"sqlite:///{(tmp_path / 'mlflow.db').as_posix()}"

    with et.start_run("unit-test-exp", "run-a", tags={"phase": "2"}, uri=uri) as run:
        assert run.active and run.run_id
        run.params({"embedding_model": "BAAI/bge-small-en-v1.5", "none_param": None})
        run.metrics({"Recall@5": 0.9, "MRR@10": 0.7, "latency_ms.p50": 12.5, "skipme": float("nan")})
        run.dict({"hello": "world"}, "results.json")
        run_id = run.run_id

    client = mlflow.tracking.MlflowClient(tracking_uri=uri)
    data = client.get_run(run_id).data

    assert data.params == {"embedding_model": "BAAI/bge-small-en-v1.5"}
    assert data.metrics == {"recall_at_5": 0.9, "mrr_at_10": 0.7, "latency_ms.p50": 12.5}
    assert data.tags["phase"] == "2"
    assert [a.path for a in client.list_artifacts(run_id)] == ["results.json"]


def test_disabled_tracker_is_a_harmless_noop():
    with et.start_run("x", enabled=False) as run:
        assert not run.active
        run.params({"a": 1}); run.metrics({"b": 1}); run.dict({}, "x.json"); run.tags({"t": 1})


def test_tracking_failure_never_breaks_the_caller(monkeypatch):
    import mlflow as m
    monkeypatch.setattr(m, "set_experiment", lambda *_: (_ for _ in ()).throw(RuntimeError("store down")))
    with et.start_run("x", uri="sqlite:///unused.db") as run:
        assert not run.active
        run.metrics({"a": 1})


def test_app_request_logging_is_off_by_default(monkeypatch):
    monkeypatch.delenv("MLFLOW_LOG_REQUESTS", raising=False)
    assert not et.request_logging_enabled()
    et.log_app_request("ask", {"a": 1}, {"b": 1})        # must not touch MLflow


# ---------------- experiment helpers ----------------

def test_top_k_ids_exact_ranking():
    matrix = np.array([[1, 0], [0, 1], [0.8, 0.6]], dtype="float32")
    assert rx.top_k_ids(matrix, ["a", "b", "c"], np.array([1, 0], dtype="float32"), 2) == ["a", "c"]


def test_top_k_ids_handles_depth_larger_than_corpus():
    matrix = np.eye(3, dtype="float32")
    assert len(rx.top_k_ids(matrix, ["a", "b", "c"], matrix[0], 50)) == 3


def test_rrf_fuse_prefers_items_ranked_by_both_lists():
    assert rx.rrf_fuse([["a", "b", "c"], ["b", "x", "a"]])[:2] == ["b", "a"]


def test_rrf_weights_shift_the_winner():
    assert rx.rrf_fuse([["a"], ["b"]], weights=[1, 3])[0] == "b"


def test_rrf_matches_the_production_implementation(app_ctx):
    from services.rag_service import rrf
    lists = [["a", "b", "c", "d"], ["c", "a", "e"], ["d", "e"]]
    assert rx.rrf_fuse(lists, weights=[1, 2, 0.5]) == rrf(*lists, weights=[1, 2, 0.5])


def test_evaluate_search_scores_and_times_each_query():
    rows = [{"query": "q1", "paper_id": "a"}, {"query": "q2", "paper_id": "z"}]
    metrics, rankings, lats = rx.evaluate_search(
        ["q1", "q2"], ["a", "z"], lambda q, d: ["a", "b"] if q == "q1" else ["b", "z"], ks=(1, 2))
    assert metrics["Recall@1"] == 0.5 and metrics["Recall@2"] == 1.0
    assert len(lats) == 2 and all(l >= 0 for l in lats)
    table = rx.rank_table(rows, rankings)
    assert [t["rank"] for t in table] == [1, 2]


def test_summarize_and_markdown_table():
    summary = rx.summarize_run("cfg", {"p": 1}, {"Recall@1": 0.5, "Recall@5": 0.8, "Recall@10": 0.9,
                                                "MRR@10": 0.6, "NDCG@10": 0.7}, [1.0, 2.0, 3.0])
    assert summary["metrics"]["latency_ms.p50"] == 2.0
    table = rx.comparison_markdown([summary])
    assert "| cfg | 0.500 | 0.800 | 0.900 | 0.600 | 0.700 | 2.00 |" in table


def test_record_writes_json_and_logs_to_mlflow(tmp_path, monkeypatch):
    uri = f"sqlite:///{(tmp_path / 'mlflow.db').as_posix()}"
    monkeypatch.setenv("MLFLOW_TRACKING_URI", uri)
    monkeypatch.setattr(rx, "RESULTS_DIR", str(tmp_path / "results"))
    summary = rx.summarize_run("My Cfg", {"backend": "faiss"}, {"Recall@5": 1.0}, [1.0])
    path = rx.record(summary, [{"query": "q", "gold": "a", "rank": 1, "style": "legacy"}], "unit-exp", True)
    assert os.path.exists(path)
    runs = mlflow.search_runs(experiment_names=["unit-exp"])
    assert len(runs) == 1 and runs.iloc[0]["metrics.recall_at_5"] == 1.0
