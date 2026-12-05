"""Phase 4: similarity threshold, query rewrite / fallback, optional CrossEncoder reranker."""

import time
from types import SimpleNamespace

import pytest

from services import reranker, search_pipeline as sp
from services.search_service import SearchHit, SearchResult


def hit(pid, score, title=None):
    return SearchHit(SimpleNamespace(id=pid, title=title or f"Title {pid}", abstract=f"Abstract {pid}", categories="cs.AI", authors="A"), score)


def fake_search(table):
    """table: {query: [(id, score), ...]}; records every query asked."""

    asked = []

    def search(query, top_k=20, backend=None, filters=None):
        asked.append(query)
        return SearchResult(query=query, hits=[hit(i, s) for i, s in table.get(query, [])])

    search.asked = asked
    return search


@pytest.fixture(autouse=True)
def clean_env(monkeypatch):
    for name in ("SEARCH_MIN_SIMILARITY", "SEARCH_WEAK_SCORE", "SEARCH_LLM_REWRITE", "RERANK_ENABLED"):
        monkeypatch.delenv(name, raising=False)
    reranker.reset()
    reranker._loader = None
    yield
    reranker.reset()
    reranker._loader = None


# ---------------- threshold ----------------

def test_strong_results_pass_through_without_rewrite(monkeypatch):
    search = fake_search({"graph networks": [("a", 0.8), ("b", 0.7)]})
    monkeypatch.setattr(sp, "search_papers", search)
    out = sp.run_search("graph networks")
    assert [h.paper.id for h in out.hits] == ["a", "b"] and not out.rewritten and not out.notice
    assert search.asked == ["graph networks"]


def test_hits_below_the_floor_are_dropped(monkeypatch):
    monkeypatch.setattr(sp, "search_papers", fake_search({"q": [("a", 0.8), ("b", 0.1)]}))
    assert [h.paper.id for h in sp.run_search("q").hits] == ["a"]


def test_floor_is_configurable(monkeypatch):
    monkeypatch.setenv("SEARCH_MIN_SIMILARITY", "0.6")
    monkeypatch.setattr(sp, "search_papers", fake_search({"q": [("a", 0.8), ("b", 0.5)]}))
    assert [h.paper.id for h in sp.run_search("q").hits] == ["a"]


def test_hits_without_scores_are_kept(monkeypatch):
    monkeypatch.setattr(sp, "search_papers", fake_search({"q": [("a", None)]}))
    assert len(sp.run_search("q").hits) == 1


# ---------------- rewrite / fallback ----------------

def test_deterministic_rewrite_strips_question_words():
    assert sp.deterministic_rewrite("What is the best way to train deep graph neural networks?") == "is train deep graph neural networks" or \
        "graph neural networks" in sp.deterministic_rewrite("What is the best way to train deep graph neural networks?")
    assert "what" not in sp.deterministic_rewrite("What are transformers?").lower()


def test_weak_results_trigger_one_rewrite_and_the_better_set_wins(monkeypatch):
    original = "Can you tell me how do graph neural networks work?"
    rewritten = sp.deterministic_rewrite(original)
    assert rewritten != original
    search = fake_search({original: [("weak", 0.30)], rewritten: [("strong", 0.75)]})
    monkeypatch.setattr(sp, "search_papers", search)
    out = sp.run_search(original)
    assert out.rewritten and out.used_query == rewritten and out.rewrite_method == "keywords"
    assert [h.paper.id for h in out.hits] == ["strong"] and "rewritten" in out.notice
    assert search.asked == [original, rewritten]


def test_rewrite_that_is_not_better_keeps_the_original_and_flags_low_confidence(monkeypatch):
    original = "How do gnns work?"
    rewritten = sp.deterministic_rewrite(original)
    monkeypatch.setattr(sp, "search_papers", fake_search({original: [("a", 0.35)], rewritten: [("b", 0.30)]}))
    out = sp.run_search(original)
    assert not out.rewritten and out.low_confidence and "closest matches" in out.notice and out.hits[0].paper.id == "a"


def test_nothing_relevant_gives_an_honest_empty_state(monkeypatch):
    monkeypatch.setattr(sp, "search_papers", fake_search({}))
    out = sp.run_search("zzzz qqqq")
    assert out.hits == [] and "No papers were similar enough" in out.notice


def test_llm_rewrite_is_used_when_enabled_and_falls_back_when_it_fails(monkeypatch):
    original = "Tell me about stuff with graphs"
    search = fake_search({original: [("w", 0.3)], "graph neural networks": [("s", 0.8)]})
    monkeypatch.setattr(sp, "search_papers", search)
    monkeypatch.setattr(sp, "llm_rewrite", lambda q: "graph neural networks")
    out = sp.run_search(original, use_llm_rewrite=True)
    assert out.rewrite_method == "llm" and out.used_query == "graph neural networks"

    monkeypatch.setattr(sp, "llm_rewrite", lambda q: None)
    det = sp.deterministic_rewrite(original)
    search2 = fake_search({original: [("w", 0.3)], det: [("s2", 0.8)]})
    monkeypatch.setattr(sp, "search_papers", search2)
    out2 = sp.run_search(original, use_llm_rewrite=True)
    assert out2.rewrite_method == "keywords" and out2.hits[0].paper.id == "s2"


def test_llm_rewrite_function_survives_an_outage(app_ctx):
    from tests.conftest import FakeGemini
    FakeGemini.fail = True
    assert sp.llm_rewrite("anything") is None
    FakeGemini.fail = False
    FakeGemini.reply = '"graph neural networks"\nextra line'
    assert sp.llm_rewrite("gnns?") == "graph neural networks"


def test_search_page_shows_the_notice_and_the_rewritten_query(logged_in, monkeypatch):
    from routes import search as route
    original = "Can you tell me how do graph neural networks work?"
    rewritten = sp.deterministic_rewrite(original)
    monkeypatch.setattr(sp, "search_papers", fake_search({original: [("p0", 0.3)], rewritten: [("p1", 0.8)]}))
    page = logged_in.get("/search?q=" + original.replace(" ", "+")).get_data(as_text=True)
    assert "rewritten from your question" in page and rewritten in page and "/paper/p1/ask" in page
    from models.search_history import SearchHistory
    row = SearchHistory.query.one()
    assert row.rewritten and row.used_query == rewritten


# ---------------- reranker ----------------

class FakeCE:
    def __init__(self, scores=None, error=None, delay=0.0):
        self.scores, self.error, self.delay, self.calls = scores, error, delay, []

    def predict(self, pairs):
        self.calls.append(pairs)
        time.sleep(self.delay)
        if self.error:
            raise self.error
        return self.scores if self.scores is not None else [0.0] * len(pairs)


def hits3():
    return [hit("a", 0.9), hit("b", 0.8), hit("c", 0.7)]


def test_reranker_is_off_by_default():
    out, info = reranker.rerank("q", hits3())
    assert [h.paper.id for h in out] == ["a", "b", "c"] and info == {"used": False, "reason": "disabled", "ms": 0.0}


def test_reranker_reorders_by_cross_encoder_score(monkeypatch):
    monkeypatch.setenv("RERANK_ENABLED", "1")
    model = FakeCE(scores=[0.1, 0.9, 0.5])
    reranker._loader = lambda: model
    out, info = reranker.rerank("graph", hits3())
    assert [h.paper.id for h in out] == ["b", "c", "a"] and info["used"]
    assert model.calls[0][0][0] == "graph" and "Title a" in model.calls[0][0][1]


def test_only_top_n_are_rescored_and_the_tail_keeps_its_order(monkeypatch):
    monkeypatch.setenv("RERANK_ENABLED", "1")
    reranker._loader = lambda: FakeCE(scores=[0.1, 0.9])
    out, _ = reranker.rerank("q", hits3(), top_n=2)
    assert [h.paper.id for h in out] == ["b", "a", "c"]


def test_reranker_failure_falls_back_to_the_original_order_and_cools_down(monkeypatch):
    monkeypatch.setenv("RERANK_ENABLED", "1")
    model = FakeCE(error=RuntimeError("CUDA out of memory"))
    reranker._loader = lambda: model
    out, info = reranker.rerank("q", hits3())
    assert [h.paper.id for h in out] == ["a", "b", "c"] and not info["used"] and "out of memory" in info["reason"]
    out2, info2 = reranker.rerank("q", hits3())
    assert "cooling down" in info2["reason"] and len(model.calls) == 1        # not retried during cooldown


def test_reranker_missing_model_is_not_fatal(monkeypatch):
    monkeypatch.setenv("RERANK_ENABLED", "1")

    def no_model():
        raise OSError("model not downloaded")
    reranker._loader = no_model
    out, info = reranker.rerank("q", hits3())
    assert len(out) == 3 and not info["used"]


def test_reranker_timeout_falls_back(monkeypatch):
    monkeypatch.setenv("RERANK_ENABLED", "1")
    monkeypatch.setenv("RERANK_TIMEOUT_SECONDS", "0.05")
    reranker._loader = lambda: FakeCE(scores=[0.1, 0.9, 0.5], delay=0.4)
    out, info = reranker.rerank("q", hits3())
    assert [h.paper.id for h in out] == ["a", "b", "c"] and "timed out" in info["reason"]


def test_wrong_score_count_is_rejected(monkeypatch):
    monkeypatch.setenv("RERANK_ENABLED", "1")
    reranker._loader = lambda: FakeCE(scores=[0.1])
    assert not reranker.rerank("q", hits3())[1]["used"]


def test_pipeline_applies_the_reranker_after_the_threshold(monkeypatch):
    monkeypatch.setenv("RERANK_ENABLED", "1")
    reranker._loader = lambda: FakeCE(scores=[0.1, 0.9])
    monkeypatch.setattr(sp, "search_papers", fake_search({"q": [("a", 0.9), ("b", 0.8), ("low", 0.05)]}))
    out = sp.run_search("q")
    assert [h.paper.id for h in out.hits] == ["b", "a"] and out.rerank["used"]
