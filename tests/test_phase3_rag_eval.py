"""Phase 3: RAGAS / DeepEval wiring, judge safety, aggregation, report, retrieval configs."""

import json
import math
import os
import sys

import numpy as np
import pytest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "evaluation"))

import judges                      # noqa: E402
import rag_eval as re_             # noqa: E402
import rag_metrics as rmx          # noqa: E402

from tests.conftest import FakeIndex   # noqa: E402

SAMPLE = {"id": "q1", "question": "How do GNNs over-smooth?",
          "answer": "Graph networks over-smooth [1]. Depth hurts accuracy [1].",
          "contexts": ["Graph networks over-smooth with depth.", "Unrelated context."],
          "reference": "GNNs over-smooth as depth grows."}


# ---------------- judge safety ----------------

def test_strip_fences_and_loose_json():
    assert judges.strip_fences('```json\n{"a": 1}\n```') == '{"a": 1}'
    assert judges.parse_json_loose('Sure! {"a": [1, 2]} hope that helps') == {"a": [1, 2]}
    assert judges.parse_json_loose("[1, 2]") == [1, 2]
    with pytest.raises(judges.JudgeError):
        judges.parse_json_loose("no json here")


def test_judge_never_grades_a_service_failure_message():
    from services.llm import LLM_UNAVAILABLE
    judge = judges.JudgeLLM(call_fn=lambda p: LLM_UNAVAILABLE, min_interval=0)
    with pytest.raises(judges.JudgeError):
        judge("x")


def test_quota_error_is_remembered_and_stops_further_calls():
    def boom(prompt):
        raise RuntimeError("429 You exceeded your current quota")
    judge = judges.JudgeLLM(call_fn=boom, min_interval=0)
    with pytest.raises(judges.JudgeQuotaExceeded):
        judge("x")
    assert judge.quota_hit
    with pytest.raises(judges.JudgeQuotaExceeded):
        judge("y")
    assert judge.calls == 1                       # the second call never reached the model


def test_judge_throttles_calls():
    import time
    judge = judges.JudgeLLM(call_fn=lambda p: "ok", min_interval=0.15)
    start = time.monotonic()
    judge("a"); judge("b")
    assert time.monotonic() - start >= 0.14


# ---------------- RAGAS end to end with a stub judge ----------------

def ragas_stub(prompt):
    if "Break down each sentence into one or more fully understandable statements" in prompt:
        return '```json\n{"statements": ["Graph networks over-smooth.", "Depth hurts accuracy."]}\n```'
    if "judge the faithfulness of a series of statements" in prompt:
        return json.dumps({"statements": [
            {"statement": "a", "reason": "in context", "verdict": 1},
            {"statement": "b", "reason": "not in context", "verdict": 0}]})
    if "useful in arriving at the given answer" in prompt:
        return json.dumps({"reason": "useful", "verdict": 1})
    if "attributed to the given context" in prompt:
        return json.dumps({"classifications": [{"statement": "s", "reason": "r", "attributed": 1},
                                               {"statement": "t", "reason": "r", "attributed": 0}]})
    if "noncommittal" in prompt:
        return json.dumps({"question": "How do GNNs over-smooth?", "noncommittal": 0})
    return "{}"


def test_ragas_scorer_returns_the_four_canonical_metrics():
    judge = judges.JudgeLLM(call_fn=ragas_stub, min_interval=0)
    enc = lambda texts: np.tile(np.array([[1.0, 0.0, 0.0]]), (len(texts), 1))
    scorer = rmx.RagasScorer(judges.make_ragas_llm(judge), judges.make_ragas_embeddings(enc))
    scores = scorer.score(SAMPLE)
    assert set(scores) == set(rmx.METRICS)
    assert scores["faithfulness"] == pytest.approx(0.5)        # 1 of 2 statements supported
    assert scores["context_recall"] == pytest.approx(0.5)      # 1 of 2 reference statements attributed
    assert scores["answer_relevancy"] == pytest.approx(1.0)    # identical embeddings
    assert scores["context_precision"] > 0.9
    assert judge.calls >= 5


def test_ragas_garbage_from_the_judge_gives_nan_not_zero():
    judge = judges.JudgeLLM(call_fn=lambda p: "I refuse", min_interval=0)
    enc = lambda texts: np.ones((len(texts), 3))
    scorer = rmx.RagasScorer(judges.make_ragas_llm(judge), judges.make_ragas_embeddings(enc))
    scores = scorer.score(SAMPLE)
    assert all(math.isnan(v) for v in scores.values())


# ---------------- DeepEval end to end with a stub judge ----------------

def deepeval_stub(prompt):
    # Superset JSON: each DeepEval schema (Truths, Claims, Statements, Verdicts) takes the field it needs.
    return json.dumps({"truths": ["t1"], "claims": ["c1", "c2"], "statements": ["s1", "s2"],
                       "verdicts": [{"verdict": "yes", "reason": "r"}, {"verdict": "no", "reason": "r"}],
                       "reason": "ok"})


def test_deepeval_scorer_returns_the_four_canonical_metrics():
    judge = judges.JudgeLLM(call_fn=deepeval_stub, min_interval=0)
    scorer = rmx.DeepEvalScorer(judges.make_deepeval_llm(judge))
    scores, errors = scorer.score(SAMPLE)
    assert set(scores) == set(rmx.METRICS)
    assert scores["faithfulness"] == pytest.approx(0.5)
    assert scores["answer_relevancy"] == pytest.approx(0.5)
    assert not any(math.isnan(v) for v in scores.values()), errors


def test_deepeval_bad_json_is_reported_per_metric_as_nan_with_reason():
    judge = judges.JudgeLLM(call_fn=lambda p: "not json", min_interval=0)
    scores, errors = rmx.DeepEvalScorer(judges.make_deepeval_llm(judge)).score(SAMPLE)
    assert all(math.isnan(v) for v in scores.values())
    assert set(errors) == set(rmx.METRICS)


# ---------------- aggregation ----------------

def test_aggregate_ignores_nan_and_counts_them():
    out = rmx.aggregate([{"faithfulness": 1.0}, {"faithfulness": float("nan")}, {"faithfulness": 0.0}])
    assert out["faithfulness"] == {"mean": 0.5, "n_valid": 2, "n_nan": 1}
    assert math.isnan(out["context_recall"]["mean"]) and out["context_recall"]["n_valid"] == 0


# ---------------- jsonl cache / sampling ----------------

def test_jsonl_roundtrip_and_truncated_last_line(tmp_path):
    p = str(tmp_path / "x.jsonl")
    re_.append_jsonl(p, {"a": 1}); re_.append_jsonl(p, {"a": 2})
    with open(p, "a") as f:
        f.write('{"a": 3')                         # crash mid-write
    assert re_.read_jsonl(p) == [{"a": 1}, {"a": 2}]
    assert re_.read_jsonl(str(tmp_path / "missing.jsonl")) == []


def test_sampling_is_deterministic_and_filters_by_style():
    rows = [{"query": f"q{i}", "paper_id": f"p{i}", "style": "paraphrase" if i % 2 else "keyword"} for i in range(20)]
    a = re_.sample_queries(rows, 5, seed=1, styles={"paraphrase"})
    assert a == re_.sample_queries(list(reversed(rows)), 5, seed=1, styles={"paraphrase"})
    assert len(a) == 5 and all(r["style"] == "paraphrase" for r in a)


# ---------------- retrieval configurations through the real pipeline ----------------

def test_faiss_dense_and_hybrid_configs_rank_via_production_code(app_ctx):
    FakeIndex.next = ([0.2, 0.4], [2, 0])
    assert re_.retrieve_ids("faiss-dense", "anything", 2) == ["p2", "p0"]
    hybrid = re_.retrieve_ids("hybrid-faiss", "Title p2", 3)
    assert hybrid[0] == "p2"                      # dense and BM25 agree


def test_bm25_config_uses_keywords(app_ctx):
    assert re_.retrieve_ids("bm25", "Abstract p3", 2)[0] == "p3"


def test_qdrant_config_refuses_to_fall_back_silently(app_ctx, monkeypatch):
    from services import qdrant_retrieval, vector_store as vs
    from qdrant_client import QdrantClient

    class Dead(vs.VectorStore):
        def search(self, *a, **k):
            raise vs.VectorStoreUnavailable("down")

    vs.reset_store(Dead(client=QdrantClient(":memory:"), settings=vs.QdrantSettings(path=":memory:")))
    qdrant_retrieval.reset_cooldown()
    try:
        with pytest.raises(RuntimeError):
            re_.retrieve_ids("qdrant-dense", "x", 3)
    finally:
        vs.reset_store(None)
        qdrant_retrieval.reset_cooldown()


def test_evaluate_retrieval_scores_with_a_fake_retriever():
    rows = [{"query": "a", "paper_id": "p1", "style": "keyword"}, {"query": "b", "paper_id": "p9", "style": "paraphrase"}]
    result = re_.evaluate_retrieval("bm25", rows, retrieve=lambda c, q, k: ["p1", "p2"])
    assert result["metrics"]["Recall@1"] == 0.5 and result["by_style"]["keyword"]["Recall@1"] == 1.0
    assert result["latency_ms"]["p50"] >= 0


# ---------------- the detailed RAG result ----------------

def test_answer_question_detailed_exposes_contexts_and_timings(app_ctx):
    from services.rag_service import answer_question_detailed
    FakeIndex.next = ([0.2, 0.4], [0, 1])
    result = answer_question_detailed("explain p0", retrieval_mode="dense", backend="faiss", use_fulltext=False)
    assert result.is_real_answer and [p.id for p in result.papers] == ["p0", "p1"]
    assert result.contexts[0].startswith("Title p0") and "Abstract p0" in result.contexts[0]
    assert {"retrieval", "llm", "total"} <= set(result.timings_ms)
    assert result.backend == "faiss" and not result.used_fulltext


def test_generate_false_makes_no_llm_call(app_ctx):
    from services.rag_service import answer_question_detailed
    from tests.conftest import FakeGemini
    FakeIndex.next = ([0.2], [0])
    result = answer_question_detailed("explain p0", retrieval_mode="dense", use_fulltext=False, generate=False)
    assert result.papers and FakeGemini.prompts == []


# ---------------- report ----------------

def test_report_aggregates_and_never_invents_numbers():
    retrieval = {"configs": [{"config": "bm25", "n_queries": 10, "corpus_size": 35000,
                              "metrics": {"Recall@1": 0.5, "Recall@5": 0.7, "Recall@10": 0.8, "MRR@10": 0.6, "NDCG@10": 0.65},
                              "latency_ms": {"p50": 5.0, "p95": 9.0}}]}
    gens = [{"config": "bm25", "id": "a", "is_real_answer": True, "gold_in_sources": True, "timings_ms": {"retrieval": 10, "llm": 100, "total": 110}},
            {"config": "bm25", "id": "b", "is_real_answer": False, "gold_in_sources": False, "timings_ms": {"retrieval": 20}}]
    judged = [{"framework": "ragas", "config": "bm25", "id": "a",
               "scores": {"faithfulness": 1.0, "answer_relevancy": float("nan"), "context_precision": 0.5, "context_recall": 0.5}}]
    report = re_.build_report(retrieval, gens, judged)
    assert report["generation"]["bm25"]["refusals_or_failures"] == 1
    assert report["generation"]["bm25"]["gold_paper_in_sources"] == 0.5
    assert report["generation"]["bm25"]["avg_retrieval_ms"] == 15.0
    stats = report["judged"]["ragas"]["bm25"]["metrics"]
    assert stats["faithfulness"]["mean"] == 1.0 and stats["answer_relevancy"]["n_valid"] == 0
    md = re_.render_markdown(report, {"generated_at": "now", "judge_model": "m"})
    assert "| bm25 | 10 | 0.500 |" in md and "n/a (0)" in md


def test_empty_report_says_not_run_instead_of_showing_numbers():
    md = re_.render_markdown(re_.build_report(None, [], []), {"generated_at": "now", "judge_model": ""})
    assert md.count("Not run yet") == 3
