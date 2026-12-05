"""
Safe, incremental updates of the FAISS baseline index and ``paper_ids.pkl``.

The FAISS index and the id list are positional: vector ``i`` belongs to
``paper_ids[i]``.  This module keeps them in lock-step:

* ``missing_ids`` finds papers that are in MySQL but not in the index, so
  already-embedded papers are NEVER embedded again.
* ``append_vectors`` validates, backs up the old files and writes the new
  ones atomically (write to ``*.tmp`` then ``os.replace``), so a crash cannot
  leave a half-written index.

It has no Flask / SQLAlchemy / model dependency and works with any
``faiss.IndexFlat*``.
"""

from __future__ import annotations

import os
import pickle
import shutil
import time
from typing import Iterable, Sequence

import numpy as np


class IndexConsistencyError(Exception):
    """FAISS index, id list or new vectors disagree."""


def missing_ids(database_ids: Iterable[str], indexed_ids: Iterable[str]):
    """Ids present in the database but absent from the index (sorted, stable)."""

    indexed = set(indexed_ids)

    return sorted(pid for pid in set(database_ids) if pid not in indexed)


def load_index(emb_dir: str):
    import faiss

    index = faiss.read_index(os.path.join(emb_dir, "papers.index"))

    with open(os.path.join(emb_dir, "paper_ids.pkl"), "rb") as handle:
        paper_ids = pickle.load(handle)

    if index.ntotal != len(paper_ids):
        raise IndexConsistencyError(
            f"papers.index has {index.ntotal} vectors but paper_ids.pkl has "
            f"{len(paper_ids)} ids"
        )

    if len(set(paper_ids)) != len(paper_ids):
        raise IndexConsistencyError("paper_ids.pkl contains duplicate ids")

    return index, paper_ids


def _atomic_pickle(obj, path):
    tmp = path + ".tmp"

    with open(tmp, "wb") as handle:
        pickle.dump(obj, handle)

    os.replace(tmp, path)


def append_vectors(
    emb_dir: str,
    new_ids: Sequence[str],
    new_vectors,
    backup: bool = True,
    update_npy: bool = True,
):
    """
    Append vectors for ``new_ids`` to ``papers.index`` / ``paper_ids.pkl``.

    Refuses duplicates, dimension mismatches and non-unit vectors, so the
    "L2 ranking == cosine ranking" property of the baseline is preserved.
    Returns a summary dict.
    """

    import faiss

    new_vectors = np.asarray(new_vectors, dtype="float32")

    if len(new_ids) != len(new_vectors):
        raise IndexConsistencyError(
            f"{len(new_ids)} ids but {len(new_vectors)} vectors"
        )

    if not len(new_ids):
        return {"added": 0, "total": None}

    index, paper_ids = load_index(emb_dir)

    if new_vectors.ndim != 2 or new_vectors.shape[1] != index.d:
        raise IndexConsistencyError(
            f"new vectors have shape {new_vectors.shape}, index dimension is {index.d}"
        )

    if len(set(new_ids)) != len(new_ids):
        raise IndexConsistencyError("new ids contain duplicates")

    overlap = set(new_ids) & set(paper_ids)

    if overlap:
        raise IndexConsistencyError(
            f"{len(overlap)} ids are already indexed (e.g. {sorted(overlap)[:3]})"
        )

    norms = np.linalg.norm(new_vectors, axis=1)

    if not np.allclose(norms, 1.0, atol=1e-3):
        raise IndexConsistencyError(
            "new vectors are not L2-normalised "
            f"(norm range {norms.min():.4f}-{norms.max():.4f})"
        )

    index_path = os.path.join(emb_dir, "papers.index")
    ids_path = os.path.join(emb_dir, "paper_ids.pkl")
    npy_path = os.path.join(emb_dir, "paper_embeddings.npy")

    if backup:
        stamp = time.strftime("%Y%m%d-%H%M%S")
        backup_dir = os.path.join(emb_dir, f"backup-{stamp}")
        os.makedirs(backup_dir, exist_ok=True)

        for path in (index_path, ids_path, npy_path):
            if os.path.exists(path):
                shutil.copy2(path, backup_dir)

    index.add(new_vectors)

    combined_ids = list(paper_ids) + list(new_ids)

    tmp_index = index_path + ".tmp"
    faiss.write_index(index, tmp_index)

    if update_npy:
        everything = index.reconstruct_n(0, index.ntotal).astype("float32")
        tmp_npy = npy_path + ".tmp.npy"
        np.save(tmp_npy, everything)
        os.replace(tmp_npy, npy_path)

    # Index first, ids last: if the process dies between the two, the
    # mismatch is detected by load_index() instead of silently mis-mapping.
    os.replace(tmp_index, index_path)
    _atomic_pickle(combined_ids, ids_path)

    return {"added": len(new_ids), "total": index.ntotal}
