"""
Test setup. The heavy libraries (torch / sentence-transformers / FAISS / Gemini) are replaced with tiny
fakes BEFORE the app is imported, so the tests run in seconds on any machine and in GitHub Actions,
with no model download, no GPU, no API key and no MySQL (SQLite in memory is used).
"""
import os
import pickle
import sys
import tempfile
import types

import numpy as np
import pytest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

# ---- environment (must be set before importing the app) ----
IDS = ["p0", "p1", "p2", "p3"]
EMB_TMP = tempfile.mkdtemp()
with open(os.path.join(EMB_TMP, "paper_ids.pkl"), "wb") as f:
    pickle.dump(IDS, f)
os.environ.update(
    EMBEDDINGS_DIR=EMB_TMP, DATABASE_URL="sqlite://", SECRET_KEY="test-secret", GEMINI_API_KEY="test-key"
)


# ---- fakes for heavy dependencies ----
class FakeIndex:
    """Returns whatever the test put in FakeIndex.next = ([distances], [indices])."""
    next = ([0.1, 0.2], [0, 1])

    def search(self, vectors, k):
        d, i = FakeIndex.next
        return np.array([d[:k]], dtype="float32"), np.array([i[:k]])

    def reconstruct(self, pos):
        return np.zeros(384, dtype="float32")


fake_faiss = types.ModuleType("faiss")
import importlib.machinery
fake_faiss.__spec__ = importlib.machinery.ModuleSpec("faiss", None)   # libs such as `datasets` call find_spec("faiss")
fake_faiss.read_index = lambda path: FakeIndex()
fake_faiss.__spec__ = importlib.machinery.ModuleSpec("faiss", None)
sys.modules["faiss"] = fake_faiss


class FakeSentenceTransformer:
    def __init__(self, *a, **k): pass
    def encode(self, texts, **k): return np.zeros((len(texts), 384), dtype="float32")


fake_st = types.ModuleType("sentence_transformers")
fake_st.SentenceTransformer = FakeSentenceTransformer
fake_st.__spec__ = importlib.machinery.ModuleSpec("sentence_transformers", None)
sys.modules["sentence_transformers"] = fake_st


class FakeTextEmbedding:
    seen = []                       # every text sent for encoding
    def __init__(self, model_name=None, cache_dir=None, **k): pass
    def embed(self, texts, **k):
        for t in texts:
            FakeTextEmbedding.seen.append(t)
            yield np.arange(1, 385, dtype="float32")     # not unit length on purpose


fake_fastembed = types.ModuleType("fastembed")
fake_fastembed.TextEmbedding = FakeTextEmbedding
fake_fastembed.__spec__ = importlib.machinery.ModuleSpec("fastembed", None)
sys.modules["fastembed"] = fake_fastembed


class FakeGemini:
    prompts = []          # every prompt sent
    reply = "Answer [1]."  # what the "LLM" says
    fail = False          # set True to simulate an outage
    fail_with = "simulated Gemini outage"   # the error text raised when fail is True


class _FakeModel:
    def __init__(self, name): pass
    def generate_content(self, prompt, **kwargs):
        FakeGemini.prompts.append(prompt)
        if FakeGemini.fail:
            raise RuntimeError(FakeGemini.fail_with)
        return types.SimpleNamespace(text=FakeGemini.reply)


fake_genai = types.ModuleType("google.generativeai")
fake_genai.configure = lambda **k: None
fake_genai.GenerativeModel = _FakeModel

# Attach the fake to the REAL "google" namespace package when it exists.
# Replacing the whole package hides google.protobuf, which qdrant-client
# (and the real google-generativeai) import.
try:
    import google as fake_google
except ImportError:
    fake_google = types.ModuleType("google")
    fake_google.__spec__ = importlib.machinery.ModuleSpec("google", None)
    sys.modules["google"] = fake_google

fake_google.generativeai = fake_genai
fake_genai.__spec__ = importlib.machinery.ModuleSpec("google.generativeai", None)
sys.modules["google.generativeai"] = fake_genai


# ---- fixtures ----
@pytest.fixture()
def app_ctx():
    from app import app
    from models import db
    from models.paper import Paper
    app.config["TESTING"] = True
    app.config["WTF_CSRF_ENABLED"] = False
    app.config["RATELIMIT_ENABLED"] = False
    # Rate-limit counters live in process memory; without a reset, earlier
    # tests use up e.g. the register limit and later tests fail by order.
    from extensions import limiter
    limiter.reset()
    with app.app_context():
        db.drop_all()
        db.create_all()
        db.session.add_all(
            [Paper(id=i, title=f"Title {i}", authors="A", abstract=f"Abstract {i}", categories="cs.AI") for i in IDS]
        )
        db.session.commit()
        FakeGemini.prompts.clear()
        FakeGemini.reply, FakeGemini.fail = "Answer [1].", False
        FakeGemini.fail_with = "simulated Gemini outage"
        FakeIndex.next = ([0.1, 0.2], [0, 1])
        yield app


@pytest.fixture()
def client(app_ctx):
    return app_ctx.test_client()


@pytest.fixture()
def logged_in(client):
    from models import db
    from models.user import User
    user = User(username="alice", email="alice@example.com", password_hash="x")
    db.session.add(user)
    db.session.commit()
    with client.session_transaction() as s:
        s["user_id"], s["username"] = user.id, "alice"
    return client

@pytest.fixture(autouse=True)
def _reset_llm_quota_cooldown():
    from services import llm

    reset = getattr(llm, "reset_quota_cooldown", None)

    if reset:
        reset()

    yield

    if reset:
        reset()