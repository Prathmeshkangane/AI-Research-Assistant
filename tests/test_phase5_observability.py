"""Phase 5/6: stage telemetry, MLflow, DeepEval scoring of real answers, index status, corpus plan."""

import importlib.util
import json
import logging
import math
import os
import sys
from types import SimpleNamespace

import pytest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "evaluation"))

from services import telemetry                                   # noqa: E402


def load_script(name):
    spec = importlib.util.spec_from_file_location(name, os.path.join(ROOT, "scripts", name + ".py"))
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


# ---------------- telemetry ----------------

def test_stage_timer_accumulates_and_reports_total():
    timer = telemetry.StageTimer()
    with timer.stage("a"):
        pass
    with timer.stage("a"):
        pass
    with timer.stage("b"):
        pass
    d = timer.as_dict()
    assert set(d) == {"a", "b", "total"} and d["total"] >= d["a"] >= 0


def test_timer_records_even_when_the_stage_raises():
    timer = telemetry.StageTimer()
    with pytest.raises(ValueError):
        with timer.stage("x"):
            raise ValueError
    assert "x" in timer.ms


def test_events_are_logged_as_json(caplog):
    with caplog.at_level(logging.INFO, logger="telemetry"):
        telemetry.record_event("paper_qa", {"status": "answered"}, {"n": 1}, timer=telemetry.StageTimer())
    payload = json.loads(caplog.records[-1].message)
    assert payload["event"] == "paper_qa" and payload["params"]["status"] == "answered" and "stage.total_ms" in payload["metrics"]


def test_mlflow_receives_stage_metrics_when_enabled(monkeypatch, tmp_path):
    mlflow = pytest.importorskip("mlflow")
    monkeypatch.setenv("MLFLOW_TRACKING_URI", f"sqlite:///{(tmp_path / 'm.db').as_posix()}")
    monkeypatch.setenv("MLFLOW_LOG_REQUESTS", "1")
    timer = telemetry.StageTimer()
    with timer.stage("generate"):
        pass
    telemetry.record_event("paper_qa", {"status": "answered", "mode": "abstract"}, {"answered": 1}, timer=timer)
    runs = mlflow.search_runs(experiment_names=["app-runtime"])
    assert len(runs) == 1 and runs.iloc[0]["metrics.stage.generate_ms"] >= 0 and runs.iloc[0]["params.status"] == "answered"


def test_telemetry_never_breaks_the_request(monkeypatch):
    monkeypatch.setenv("MLFLOW_LOG_REQUESTS", "1")
    monkeypatch.setenv("MLFLOW_TRACKING_URI", "sqlite:////nonexistent_dir/x/y.db")
    telemetry.record_event("search", {"a": 1}, {"b": 2})          # must not raise


def test_a_real_question_produces_a_stage_breakdown(logged_in, monkeypatch, caplog):
    from services import fulltext_service
    from tests.conftest import FakeGemini
    monkeypatch.setattr(fulltext_service, "schedule_paper_indexing", lambda *a, **k: None)
    from models import db
    from models.paper import Paper
    db.session.get(Paper, "p0").abstract = "We show that depth causes over-smoothing on citation benchmarks."
    db.session.commit()
    FakeGemini.reply = json.dumps({"answer": "Depth causes over-smoothing [S1].", "supported": True,
                                   "citations": [{"source": "S1", "quote": "depth causes over-smoothing on citation benchmarks"}]})
    with caplog.at_level(logging.INFO, logger="telemetry"):
        logged_in.post("/paper/p0/ask", data={"question": "What does depth do?"})
    events = [json.loads(r.message) for r in caplog.records if r.name == "telemetry"]
    qa = [e for e in events if e["event"] == "paper_qa"][0]
    assert qa["params"]["status"] == "answered" and qa["metrics"]["stage.generate_ms"] >= 0 and qa["metrics"]["answered"] == 1


# ---------------- DeepEval scoring of stored answers ----------------

def judge_stub(prompt):
    return json.dumps({"truths": ["t"], "claims": ["c1", "c2"], "statements": ["s1", "s2"],
                       "verdicts": [{"verdict": "yes", "reason": "r", "statement": "s"}, {"verdict": "no", "reason": "r", "statement": "s"}], "reason": "ok"})


def test_paper_qa_eval_scores_three_metrics_without_reference():
    import judges
    import paper_qa_eval as ev
    model = judges.make_deepeval_llm(judges.JudgeLLM(call_fn=judge_stub, min_interval=0))
    row = {"question": "What does depth do?", "answer": "It causes over-smoothing [S1].", "contexts": ["Depth causes over-smoothing."], "reference": None}
    scores, errors = ev.score_row(row, model)
    assert set(scores) == {"faithfulness", "answer_relevancy", "contextual_relevancy"}
    assert not any(math.isnan(v) for v in scores.values()), errors


def test_paper_qa_eval_adds_precision_and_recall_with_a_reference():
    import judges
    import paper_qa_eval as ev
    model = judges.make_deepeval_llm(judges.JudgeLLM(call_fn=judge_stub, min_interval=0))
    row = {"question": "q?", "answer": "a [S1].", "contexts": ["ctx"], "reference": "ref"}
    scores, _ = ev.score_row(row, model, with_reference=True)
    assert {"contextual_precision", "contextual_recall"} <= set(scores)


def test_paper_qa_eval_failures_are_nan_not_zero():
    import judges
    import paper_qa_eval as ev
    model = judges.make_deepeval_llm(judges.JudgeLLM(call_fn=lambda p: "garbage", min_interval=0))
    scores, errors = ev.score_row({"question": "q?", "answer": "a", "contexts": ["c"]}, model)
    assert all(math.isnan(v) for v in scores.values()) and set(errors) == set(scores)
    summary = ev.summarize([scores])
    assert summary["faithfulness"]["n_valid"] == 0 and summary["faithfulness"]["n_nan"] == 1


def test_summarize_means_ignore_nan():
    import paper_qa_eval as ev
    s = ev.summarize([{"faithfulness": 1.0}, {"faithfulness": float("nan")}, {"faithfulness": 0.5}])
    assert s["faithfulness"] == {"mean": 0.75, "n_valid": 2, "n_nan": 1}


def test_load_rows_reads_answered_rows_with_contexts(logged_in):
    import paper_qa_eval as ev
    from models import db
    from models.paper_qa import PaperQA
    db.session.add_all([
        PaperQA(user_id=1, paper_id="p0", question="q1", answer="a1", status="answered", contexts=json.dumps(["ctx"])),
        PaperQA(user_id=1, paper_id="p0", question="q2", answer="msg", status="abstained", contexts=json.dumps(["ctx"])),
        PaperQA(user_id=1, paper_id="p0", question="q3", answer="a3", status="answered", contexts="[]"),
    ])
    db.session.commit()
    db.session.remove()
    rows, counts = ev.load_rows(10, 1, True)
    assert [r["question"] for r in rows] == ["q1"] and counts == {"answered": 2, "abstained": 1}
    assert rows[0]["reference"].startswith("Abstract")


# ---------------- single-index guard + corpus plan ----------------

def test_index_status_is_consistent_when_counts_match(app_ctx, monkeypatch):
    from services import index_status as isx, semantic_search as ss
    monkeypatch.delenv("RAG_EXPECTED_PAPERS", raising=False)
    monkeypatch.setattr(ss, "index", SimpleNamespace(ntotal=4), raising=False)
    monkeypatch.setattr(ss, "paper_ids", ["p0", "p1", "p2", "p3"], raising=False)
    status = isx.index_status()
    assert status["consistent"] and status["mysql_papers"] == 4 and status["issues"] == []


def test_index_status_reports_each_kind_of_drift(app_ctx, monkeypatch):
    from services import index_status as isx, semantic_search as ss
    monkeypatch.setattr(ss, "index", SimpleNamespace(ntotal=3), raising=False)
    monkeypatch.setattr(ss, "paper_ids", ["p0", "p1"], raising=False)
    monkeypatch.setenv("RAG_EXPECTED_PAPERS", "35000")
    issues = " | ".join(isx.index_status()["issues"])
    assert "3 vectors but paper_ids has 2" in issues and "MySQL has 4 papers but the index covers 2" in issues
    assert "expected 35000" in issues


def test_index_status_never_raises(monkeypatch):
    from services import index_status as isx
    assert isx.log_index_status() is not None or True       # outside app context: still returns without raising


def test_status_endpoint_includes_the_index_report(client):
    assert "index" in client.get("/api/status").get_json()


@pytest.mark.parametrize("mysql, ids, vecs, qd, expect", [
    (None, None, None, None, "not reachable"),
    (10000, 10000, 10000, None, "import the remaining 25000"),
    (35000, 10000, 10000, None, "embed only the missing 25000"),
    (35000, 35000, 35000, 10000, "qdrant_sync.py --papers --verify"),
    (35000, 35000, 34000, None, "out of sync"),
    (35000, 35000, 35000, 35000, "Everything matches"),
])
def test_corpus_plan_gives_the_right_next_step(mysql, ids, vecs, qd, expect):
    plan = load_script("check_corpus").plan_steps(mysql, ids, vecs, qd, 35000)
    assert expect in "\n".join(plan)
