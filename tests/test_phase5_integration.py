"""Phase 5: Flask integration - JSON API, research page, search backends, status."""

import json

import pytest
from qdrant_client import QdrantClient

from services import qdrant_indexing as qi
from services import qdrant_retrieval
from services import vector_store as vs
from tests.conftest import FakeGemini, FakeIndex
from tests.test_phase4_research_agent import Script


@pytest.fixture(autouse=True)
def reset_llm_circuit():
    """Outage tests trip the Gemini circuit breaker; never leak that into other tests."""
    from services import llm
    llm.record_success()
    yield
    llm.record_success()


@pytest.fixture()
def qdrant_store(app_ctx, monkeypatch):
    """In-memory Qdrant holding the same 4 papers as the fake FAISS index."""
    import numpy as np
    from models.paper import Paper

    store = vs.VectorStore(client=QdrantClient(":memory:"), settings=vs.QdrantSettings(path=":memory:"))
    vs.reset_store(store)
    qdrant_retrieval.reset_cooldown()

    papers = Paper.query.order_by(Paper.id).all()
    rng = np.random.default_rng(3)
    vectors = rng.normal(size=(len(papers), vs.EMBEDDING_DIMENSIONS)).astype("float32")
    vectors /= np.linalg.norm(vectors, axis=1, keepdims=True)
    meta = {p.id: {"title": p.title, "categories": p.categories, "update_date": "2021-05-01"} for p in papers}
    qi.index_papers(store, [p.id for p in papers], vectors, meta)
    # test ids (p0..p3) carry no arXiv year, so set one for the year-filter test
    store.client.set_payload(store.settings.papers_collection, {"published_year": 2021},
                             points=[vs.paper_point_id(p.id) for p in papers])

    # the app encodes queries with the (fake) model; make that return a known vector
    from services import semantic_search as ss
    monkeypatch.setattr(ss, "encode_query", lambda q: vectors[1:2])
    yield store, vectors, papers
    vs.reset_store(None)
    qdrant_retrieval.reset_cooldown()


# ---------------- status ----------------

def test_status_reports_each_component_independently(client):
    data = client.get("/api/status").get_json()
    assert data["mysql"]["papers"] == 4
    assert "error" not in data["faiss"] and "model" in data["faiss"]
    assert set(data) >= {"vector_backend", "qdrant", "gpu"}


def test_status_with_qdrant(client, qdrant_store):
    data = client.get("/api/status").get_json()
    assert data["qdrant"]["available"] and data["qdrant"]["papers"] == 4


# ---------------- search ----------------

def test_search_page_still_works_on_faiss(client):
    FakeIndex.next = ([0.2, 0.4], [2, 0])
    page = client.get("/search?q=graph").get_data(as_text=True)
    assert "Title p2" in page


def test_api_search_faiss(client):
    FakeIndex.next = ([0.2, 0.4], [2, 0])
    data = client.get("/api/search?q=graph&k=2&backend=faiss").get_json()
    assert data["backend"] == "faiss" and not data["fallback"]
    assert [r["id"] for r in data["results"]] == ["p2", "p0"]
    assert data["results"][0]["score"] == pytest.approx(0.9)
    assert data["results"][0]["url"].endswith("/p2")


def test_api_search_qdrant_with_year_filter(client, qdrant_store):
    data = client.get("/api/search?q=x&backend=qdrant&k=4&year_min=2020&year_max=2022").get_json()
    assert data["backend"] == "qdrant" and data["count"] == 4 and data["results"][0]["id"] == "p1"
    none = client.get("/api/search?q=x&backend=qdrant&year_min=2023").get_json()
    assert none["count"] == 0


def test_qdrant_down_falls_back_to_faiss_and_says_so(client, app_ctx):
    class Dead(vs.VectorStore):
        def search(self, *a, **k):
            raise vs.VectorStoreUnavailable("down")
    vs.reset_store(Dead(client=QdrantClient(":memory:"), settings=vs.QdrantSettings(path=":memory:")))
    qdrant_retrieval.reset_cooldown()
    try:
        FakeIndex.next = ([0.2], [3])
        data = client.get("/api/search?q=graph&backend=qdrant").get_json()
        assert data["backend"] == "faiss" and data["fallback"] and data["results"][0]["id"] == "p3"
    finally:
        vs.reset_store(None)
        qdrant_retrieval.reset_cooldown()


@pytest.mark.parametrize("query", ["", "q=a&k=0", "q=a&k=abc", "q=a&backend=milvus", "q=a&year_min=1800"])
def test_api_search_validation(client, query):
    url = "/api/search" + ("?" + query if query else "")
    assert client.get(url).status_code == 400


def test_api_paper(client):
    assert client.get("/api/papers/p1").get_json()["title"] == "Title p1"
    assert client.get("/api/papers/nope").status_code == 404


# ---------------- research ----------------

@pytest.fixture()
def scripted_agent(monkeypatch):
    from services import research_agent as ra
    monkeypatch.setattr(ra, "default_llm", lambda: Script())


def test_research_requires_login(client):
    assert client.get("/research").status_code == 302
    assert client.post("/api/research", json={"question": "a long enough question"}).status_code == 401


def test_research_page_renders(logged_in):
    page = logged_in.get("/research").get_data(as_text=True)
    assert "Run a" in page and 'name="question"' in page


def test_api_research_end_to_end_with_real_retrieval(logged_in, scripted_agent):
    FakeIndex.next = ([0.1, 0.2, 0.3, 0.4], [0, 1, 2, 3])
    r = logged_in.post("/api/research", json={"question": "Which gaps exist in graph networks?"})
    data = r.get_json()
    assert r.status_code == 200 and not data["degraded"]
    assert {p["id"] for p in data["papers"]} <= {"p0", "p1", "p2", "p3"} and data["papers"]
    assert "## References" in data["report"]
    assert [t["node"] for t in data["trace"]][-1] == "cite"


def test_research_page_shows_report_sources_and_trace(logged_in, scripted_agent):
    FakeIndex.next = ([0.1, 0.2, 0.3, 0.4], [0, 1, 2, 3])
    page = logged_in.post("/research", data={"question": "Which gaps exist in graph networks?"}).get_data(as_text=True)
    assert "Report" in page and 'id="src-1"' in page and "How this was produced" in page


def test_research_still_returns_a_report_when_gemini_is_down(logged_in):
    FakeGemini.fail = True
    FakeIndex.next = ([0.1, 0.2], [0, 1])
    data = logged_in.post("/api/research", json={"question": "Which gaps exist in graph networks?"}).get_json()
    assert data["degraded"] and data["report"] and data["papers"]


def test_research_is_saved_to_history(logged_in, scripted_agent):
    from models.chat_history import ChatHistory
    FakeIndex.next = ([0.1, 0.2, 0.3, 0.4], [0, 1, 2, 3])
    logged_in.post("/research", data={"question": "Which gaps exist in graph networks?"})
    assert ChatHistory.query.filter(ChatHistory.question.like("[Research]%")).count() == 1


def test_research_rejects_short_questions(logged_in):
    assert logged_in.post("/api/research", json={"question": "hi"}).status_code == 400


# ---------------- compare ----------------

def test_api_compare(logged_in):
    data = logged_in.get("/api/compare?paper1=p0&paper2=p1").get_json()
    assert data["paper1"]["id"] == "p0" and data["comparison"]
    assert logged_in.get("/api/compare?paper1=p0").status_code == 400


def test_api_compare_requires_login(client):
    assert client.get("/api/compare?paper1=p0&paper2=p1").status_code == 401


# ---------------- MLflow request logging ----------------

def test_request_logging_records_ask_when_enabled(app_ctx, monkeypatch, tmp_path):
    import mlflow
    from services.rag_service import answer_question_detailed
    uri = f"sqlite:///{(tmp_path / 'm.db').as_posix()}"
    monkeypatch.setenv("MLFLOW_TRACKING_URI", uri)
    monkeypatch.setenv("MLFLOW_LOG_REQUESTS", "1")
    FakeIndex.next = ([0.2], [0])
    answer_question_detailed("explain p0", retrieval_mode="dense", use_fulltext=False)
    runs = mlflow.search_runs(experiment_names=["app-runtime"])
    assert len(runs) == 1 and runs.iloc[0]["metrics.n_sources"] == 1.0
