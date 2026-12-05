"""Phase 1: embedding recipe, incremental FAISS append, integrity checks."""

import os
import subprocess
import sys
import textwrap

import numpy as np
import pytest
from qdrant_client import QdrantClient

from services import embedding_service as es
from services import index_integrity as ii
from services import index_manager as im
from services import qdrant_indexing as qi
from services import vector_store as vs

DIM = 16
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def unit(n, seed=1, dim=DIM):
    v = np.random.default_rng(seed).normal(size=(n, dim)).astype("float32")
    return v / np.linalg.norm(v, axis=1, keepdims=True)


# ---------------- text recipe must match the 10k already embedded ----------------

def test_document_text_matches_the_original_rebuild_script():
    expected = "Title: A B. Categories: cs.LG stat.ML. Abstract: x y z"
    got = es.build_document_text("A\n  B", " cs.LG   stat.ML ", "x\ty  z")
    assert got == expected


def test_document_text_with_prefix():
    assert es.build_document_text("t", "c", "a", prefix="passage:").startswith("passage: Title: t.")


# ---------------- GPU / device ----------------

def test_explicit_device_is_respected():
    assert es.resolve_device("cpu") == "cpu"
    assert es.resolve_device("cuda:1") == "cuda:1"


def test_auto_device_never_raises():
    assert es.resolve_device("auto") in ("cpu", "cuda")


def test_gpu_info_never_raises():
    assert "cuda" in es.gpu_info()


class OOMThenOK:
    """Fails with CUDA OOM until batch_size <= 16."""
    def __init__(self):
        self.sizes = []

    def encode(self, texts, batch_size, **kw):
        self.sizes.append(batch_size)
        if batch_size > 16:
            raise RuntimeError("CUDA out of memory. Tried to allocate 20 MiB")
        return unit(len(texts), dim=8)


def test_oom_halves_the_batch_size_and_still_returns_vectors():
    model = OOMThenOK()
    out = es.encode_documents(model, ["a"] * 10, batch_size=64)
    assert out.shape == (10, 8) and out.dtype == np.float32
    assert model.sizes == [64, 32, 16]


def test_non_oom_errors_are_not_swallowed():
    class Broken:
        def encode(self, *a, **k):
            raise RuntimeError("something else")
    with pytest.raises(RuntimeError, match="something else"):
        es.encode_documents(Broken(), ["a"], batch_size=8)


def test_oom_at_minimum_batch_size_raises():
    class AlwaysOOM:
        def encode(self, *a, **k):
            raise RuntimeError("CUDA out of memory")
    with pytest.raises(RuntimeError):
        es.encode_documents(AlwaysOOM(), ["a"], batch_size=8, min_batch_size=4)


def test_empty_input_returns_empty_array():
    assert es.encode_documents(object(), []).shape[0] == 0


# ---------------- missing-id detection ----------------

def test_missing_ids_only_returns_unindexed_papers():
    assert im.missing_ids(["a", "b", "c", "d"], ["b", "d", "zzz"]) == ["a", "c"]


def test_missing_ids_empty_when_everything_is_indexed():
    assert im.missing_ids(["a", "b"], ["a", "b"]) == []


# ---------------- append to a REAL faiss index (subprocess: conftest fakes faiss) ----------------

REAL_FAISS_SCRIPT = textwrap.dedent("""
    import os, pickle, sys, tempfile
    import numpy as np
    sys.path.insert(0, {root!r})
    import faiss
    from services import index_manager as im

    d = tempfile.mkdtemp()
    rng = np.random.default_rng(0)
    def unit(n):
        v = rng.normal(size=(n, 8)).astype("float32")
        return v / np.linalg.norm(v, axis=1, keepdims=True)

    old = unit(5)
    index = faiss.IndexFlatL2(8); index.add(old)
    faiss.write_index(index, os.path.join(d, "papers.index"))
    pickle.dump(["a","b","c","d","e"], open(os.path.join(d, "paper_ids.pkl"), "wb"))
    np.save(os.path.join(d, "paper_embeddings.npy"), old)

    new = unit(3)
    res = im.append_vectors(d, ["f","g","h"], new)
    assert res == {{"added": 3, "total": 8}}, res

    idx, ids = im.load_index(d)
    assert idx.ntotal == 8 and ids == list("abcdefgh")
    # old vectors untouched, new vectors in the right positions
    assert np.allclose(idx.reconstruct_n(0, 5), old)
    assert np.allclose(idx.reconstruct_n(5, 3), new)
    assert np.load(os.path.join(d, "paper_embeddings.npy")).shape == (8, 8)
    # a backup of the old index exists
    assert any(n.startswith("backup-") for n in os.listdir(d))

    # re-adding the same ids is refused (no duplicates)
    try:
        im.append_vectors(d, ["f"], unit(1)); raise SystemExit("duplicate accepted")
    except im.IndexConsistencyError:
        pass
    # un-normalised vectors are refused
    try:
        im.append_vectors(d, ["z"], unit(1) * 3); raise SystemExit("non-unit accepted")
    except im.IndexConsistencyError:
        pass
    # wrong dimension is refused
    try:
        im.append_vectors(d, ["z"], unit(1)[:, :4]); raise SystemExit("bad dim accepted")
    except im.IndexConsistencyError:
        pass
    print("OK")
""")


def test_append_vectors_with_real_faiss():
    pytest.importorskip("faiss", reason="faiss-cpu not installed")
    result = subprocess.run(
        [sys.executable, "-c", REAL_FAISS_SCRIPT.format(root=ROOT)],
        capture_output=True, text=True,
    )
    assert result.returncode == 0 and "OK" in result.stdout, result.stdout + result.stderr


# ---------------- integrity checks against in-memory Qdrant ----------------

IDS = [f"2001.{i:05d}" for i in range(1, 21)]


def rows(ids=IDS):
    return [(i, f"Title {i}", "Author", f"Abstract {i}", "cs.LG stat.ML", "2020-01-01") for i in ids]


@pytest.fixture()
def store():
    return vs.VectorStore(client=QdrantClient(":memory:"), settings=vs.QdrantSettings(path=":memory:"))


@pytest.fixture()
def populated(store):
    v = unit(len(IDS))
    meta = {r[0]: {"title": r[1], "categories": r[4], "update_date": r[5]} for r in rows()}
    qi.index_papers(store, IDS, v, meta)
    return store, v


def test_mysql_check_passes_on_clean_data():
    assert ii.check_mysql(rows(), expected_count=20)["ok"]


def test_mysql_check_flags_duplicates_missing_metadata_and_wrong_count():
    bad = rows() + [(IDS[0], "", "A", "", "cs.LG", None)]
    report = ii.check_mysql(bad, expected_count=20)
    assert not report["ok"]
    assert report["duplicate_ids"] == [IDS[0]]
    assert report["missing_metadata"] == {"title": 1, "abstract": 1}


def test_all_checks_pass_for_a_consistent_system(populated):
    store, v = populated
    report = ii.run_all(store, rows(), DIM, len(IDS), IDS, v,
                        expected_count=20, sample=20, expected_dim=DIM)
    assert report["ok"], report


def test_qdrant_check_detects_missing_points(populated):
    store, v = populated
    store.client.delete(store.settings.papers_collection,
                        points_selector=[vs.paper_point_id(IDS[0])])
    report = ii.check_qdrant(store, IDS, expected_dim=DIM)
    assert not report["ok"] and report["in_mysql_not_qdrant"] == 1


def test_qdrant_check_detects_duplicate_points_for_one_paper(populated):
    store, v = populated
    from qdrant_client import models
    store.client.upsert(store.settings.papers_collection, points=[models.PointStruct(
        id=vs.derived_point_id("dup", IDS[0]), vector=v[0].tolist(),
        payload=vs.paper_payload(IDS[0], "t", "cs.LG", ""))])
    report = ii.check_qdrant(store, IDS, expected_dim=DIM)
    assert not report["ok"] and report["duplicate_arxiv_ids"] == [IDS[0]]


def test_qdrant_check_detects_wrong_dimension(populated):
    store, _ = populated
    assert not ii.check_qdrant(store, IDS, expected_dim=384)["ok"]


def test_faiss_check_detects_id_mismatch():
    ok = ii.check_faiss(384, 3, ["a", "b", "c"], ["a", "b", "c"])
    bad = ii.check_faiss(384, 3, ["a", "b", "c"], ["a", "b", "x"])
    assert ok["ok"] and not bad["ok"] and bad["in_mysql_not_faiss"] == 1


def test_metadata_mapping_detects_a_wrong_payload(populated):
    store, v = populated
    meta = {r[0]: {"title": r[1], "categories": r[4], "update_date": r[5]} for r in rows()}
    assert ii.check_metadata_mapping(store, meta, sample=20)["ok"]
    meta[IDS[3]]["title"] = "A different title"
    report = ii.check_metadata_mapping(store, meta, sample=20)
    assert not report["ok"] and (IDS[3], "title") in report["wrong_payload"]


def test_searchable_check_finds_every_paper_and_flags_swapped_vectors(populated):
    store, v = populated
    assert ii.check_searchable(store, IDS, v, sample=None)["ok"]
    swapped = v.copy()
    swapped[[0, 1]] = swapped[[1, 0]]
    report = ii.check_searchable(store, IDS, swapped, sample=None)
    assert not report["ok"] and report["not_found_count"] == 2


# ---------------- the build script end to end (sqlite + real faiss + fake encoder) ----------------

BUILD_SCRIPT = textwrap.dedent("""
    import os, pickle, sys, tempfile, json
    import numpy as np
    d = tempfile.mkdtemp()
    os.environ["EMBEDDINGS_DIR"] = d
    os.environ["DATABASE_URL"] = "sqlite:///" + os.path.join(d, "t.db")
    os.environ["SECRET_KEY"] = "x"
    sys.path.insert(0, {root!r}); sys.path.insert(0, os.path.join({root!r}, "scripts"))
    import faiss
    import build_embeddings_25k as b
    from services import embedding_service as es
    from models import db
    from models.paper import Paper

    app = b.make_app()
    ids = [f"2001.{{i:05d}}" for i in range(1, 8)]
    with app.app_context():
        db.create_all()
        for i in ids:
            db.session.add(Paper(id=i, title="T "+i, authors="A", abstract="Abs "+i, categories="cs.LG"))
        db.session.commit()

    def unit(n, seed):
        v = np.random.default_rng(seed).normal(size=(n, 8)).astype("float32")
        return v / np.linalg.norm(v, axis=1, keepdims=True)

    old = unit(4, 0)
    ix = faiss.IndexFlatL2(8); ix.add(old)
    faiss.write_index(ix, os.path.join(d, "papers.index"))
    pickle.dump(ids[:4], open(os.path.join(d, "paper_ids.pkl"), "wb"))
    json.dump({{"model": "fake"}}, open(os.path.join(d, "meta.json"), "w"))

    calls = []
    class Fake:
        def encode(self, texts, **k):
            calls.append(list(texts)); return unit(len(texts), len(calls) + 10)
    es.load_encoder = lambda *a, **k: Fake()

    class A: pass
    a = A(); a.limit=None; a.dry_run=True; a.device="cpu"; a.batch_size=4; a.shard_size=2; a.fp16=False; a.no_backup=True
    b.run(a)
    assert not calls and b.im.load_index(d)[0].ntotal == 4, "dry run must not embed or write"

    a.dry_run = False
    stats = b.run(a)
    texts = [t for c in calls for t in c]
    assert len(texts) == 3, texts            # ONLY the 3 missing papers were embedded
    assert texts[0].startswith("Title: T 2001.00005. Categories: cs.LG. Abstract: Abs"), texts[0]
    index, got = b.im.load_index(d)
    assert index.ntotal == 7 and got == ids
    assert np.allclose(index.reconstruct_n(0, 4), old)       # existing vectors untouched
    assert not os.listdir(b.PENDING_DIR)                     # checkpoints cleaned up

    n = len(calls)
    b.run(a)                                                 # nothing left to do
    assert len(calls) == n, "re-run must not embed anything again"
    print("OK")
""")


def test_build_script_embeds_only_missing_papers_and_is_rerunnable():
    pytest.importorskip("faiss", reason="faiss-cpu not installed")
    result = subprocess.run(
        [sys.executable, "-c", BUILD_SCRIPT.format(root=ROOT)],
        capture_output=True, text=True, cwd=ROOT,
    )
    assert result.returncode == 0 and "OK" in result.stdout, result.stdout[-1500:] + result.stderr[-2500:]


def test_full_search_sweep_uses_hnsw_and_top5_and_still_catches_a_missing_paper(populated):
    store, v = populated
    report = ii.run_all(store, rows(), DIM, len(IDS), IDS, v, expected_count=20, full_search=True, expected_dim=DIM)
    assert report["ok"] and report["searchable"]["checked"] == 20
    store.client.delete(store.settings.papers_collection, points_selector=[vs.paper_point_id(IDS[5])])
    assert not ii.run_all(store, rows(), DIM, len(IDS), IDS, v, expected_count=20, full_search=True, expected_dim=DIM)["ok"]
