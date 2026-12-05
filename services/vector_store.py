"""
Qdrant vector store wrapper.

This module is a thin, dependency-light layer around ``qdrant_client``.
It knows nothing about Flask, SQLAlchemy or the embedding model, so it can
be unit-tested with Qdrant's in-memory mode (``QDRANT_PATH=:memory:``).

Design notes
------------
* FAISS stays the baseline and the default read path.  Qdrant is opt-in
  (see ``services/qdrant_retrieval.py`` for the switch).
* Distance is Cosine.  The BGE embeddings are L2-normalised, so cosine
  ranking is identical to the ranking the existing ``IndexFlatL2`` gives.
* Every Qdrant failure is translated into one of four exceptions so callers
  never need to import qdrant_client types:

      VectorStoreError            base class
        VectorStoreUnavailable    server down / timeout / network error
        CollectionNotFound        collection missing (not synced yet)
        VectorStoreConfigError    e.g. vector size mismatch
"""

from __future__ import annotations

import logging
import os
import re
import threading
import uuid
import warnings
from dataclasses import dataclass
from typing import Optional, Sequence

import numpy as np

log = logging.getLogger(__name__)


# --------------------------------------------------
# Exceptions
# --------------------------------------------------

class VectorStoreError(Exception):
    """Base class for all vector-store failures."""


class VectorStoreUnavailable(VectorStoreError):
    """Qdrant cannot be reached (connection refused, timeout, ...)."""


class CollectionNotFound(VectorStoreError):
    """The requested collection does not exist."""


class VectorStoreConfigError(VectorStoreError):
    """The collection exists but does not match the expected configuration."""


# --------------------------------------------------
# Settings
# --------------------------------------------------

DEFAULT_URL = "http://localhost:6333"
DEFAULT_PAPERS_COLLECTION = "papers_abstract"
DEFAULT_CHUNKS_COLLECTION = "paper_chunks"

# BAAI/bge-small-en-v1.5 produces 384-dimensional vectors.
EMBEDDING_DIMENSIONS = 384


def _env_bool(env, name, default=False):
    value = env.get(name)
    if value is None:
        return default
    return str(value).strip().lower() in ("1", "true", "yes", "on")


@dataclass(frozen=True)
class QdrantSettings:
    """Connection and collection settings, read from environment variables."""

    url: str = DEFAULT_URL
    api_key: Optional[str] = None
    # If set, Qdrant runs embedded in this process ("local mode"):
    # a folder path, or ":memory:".  Takes precedence over ``url``.
    path: Optional[str] = None
    timeout: float = 5.0
    prefer_grpc: bool = False
    papers_collection: str = DEFAULT_PAPERS_COLLECTION
    chunks_collection: str = DEFAULT_CHUNKS_COLLECTION
    # Exact (brute-force) search instead of HNSW. Useful for parity checks.
    exact: bool = False

    @classmethod
    def from_env(cls, env=None):
        env = os.environ if env is None else env
        return cls(
            url=env.get("QDRANT_URL") or DEFAULT_URL,
            api_key=env.get("QDRANT_API_KEY") or None,
            path=env.get("QDRANT_PATH") or None,
            timeout=float(env.get("QDRANT_TIMEOUT", "5")),
            prefer_grpc=_env_bool(env, "QDRANT_PREFER_GRPC", False),
            papers_collection=(
                env.get("QDRANT_COLLECTION_PAPERS")
                or DEFAULT_PAPERS_COLLECTION
            ),
            chunks_collection=(
                env.get("QDRANT_COLLECTION_CHUNKS")
                or DEFAULT_CHUNKS_COLLECTION
            ),
            exact=_env_bool(env, "QDRANT_EXACT", False),
        )


# --------------------------------------------------
# Payload helpers
# --------------------------------------------------

_NEW_STYLE_ID = re.compile(r"^(\d{2})(\d{2})\.\d{4,5}")
_OLD_STYLE_ID = re.compile(
    r"^[A-Za-z\-]+(?:\.[A-Za-z]{2})?/(\d{2})(\d{2})\d{3}"
)


def published_year_from_arxiv_id(arxiv_id):
    """
    Year of first submission, derived from the arXiv identifier.

    arXiv ids encode the submission month:  ``0704.0001`` -> 2007-04 and
    ``hep-th/9901001`` -> 1999-01.  arXiv started in 1991, so a two-digit
    year >= 91 means 19xx and anything lower means 20xx.

    Returns None when the id does not match a known format.
    """

    text = (arxiv_id or "").strip()

    match = _NEW_STYLE_ID.match(text) or _OLD_STYLE_ID.match(text)

    if not match:
        return None

    yy, mm = int(match.group(1)), int(match.group(2))

    if not 1 <= mm <= 12:
        return None

    return 1900 + yy if yy >= 91 else 2000 + yy


def update_year_from_date(update_date):
    """Year from an ISO date such as ``2009-03-24`` (None if unparsable)."""

    match = re.match(r"^(\d{4})", (update_date or "").strip())

    return int(match.group(1)) if match else None


def parse_categories(categories):
    """``"cs.LG stat.ML"`` -> ``["cs.LG", "stat.ML"]``."""

    return [c for c in (categories or "").split() if c]


def paper_payload(arxiv_id, title="", categories="", update_date=""):
    """
    Payload stored next to every abstract vector.

    The abstract text is NOT stored: MySQL remains the source of truth for
    paper content, Qdrant only stores what is needed for filtering and for
    mapping a vector back to its paper.
    """

    cats = parse_categories(categories)

    return {
        "arxiv_id": arxiv_id,
        "title": (title or "").strip()[:500],
        "categories": cats,
        "primary_category": cats[0] if cats else None,
        "published_year": published_year_from_arxiv_id(arxiv_id),
        "update_year": update_year_from_date(update_date),
    }


def paper_point_id(arxiv_id):
    """
    Deterministic UUID for a paper.

    Qdrant point ids must be unsigned integers or UUIDs, and arXiv ids such
    as ``hep-th/9901001`` are neither.  uuid5 makes upserts idempotent; the
    authoritative mapping back to the paper is ``payload["arxiv_id"]``.
    """

    return str(uuid.uuid5(uuid.NAMESPACE_URL, f"arxiv:{arxiv_id}"))


def derived_point_id(*parts):
    """Deterministic UUID for any composite key (collection, paper, chunk)."""

    return str(uuid.uuid5(uuid.NAMESPACE_URL, ":".join(str(p) for p in parts)))


# --------------------------------------------------
# Filters
# --------------------------------------------------

@dataclass(frozen=True)
class SearchFilters:
    """
    Metadata filters usable on both abstract and chunk collections.

    * ``arxiv_ids``  - restrict to these papers
    * ``categories`` - paper has ANY of these exact arXiv categories
    * ``year_min`` / ``year_max`` - inclusive range on ``published_year``
    """

    arxiv_ids: Optional[Sequence[str]] = None
    categories: Optional[Sequence[str]] = None
    year_min: Optional[int] = None
    year_max: Optional[int] = None

    def is_empty(self):
        return (
            not self.arxiv_ids
            and not self.categories
            and self.year_min is None
            and self.year_max is None
        )

    def to_qdrant(self):
        """Translate to a ``qdrant_client.models.Filter`` (None if empty)."""

        if self.is_empty():
            return None

        from qdrant_client import models

        must = []

        if self.arxiv_ids:
            must.append(
                models.FieldCondition(
                    key="arxiv_id",
                    match=models.MatchAny(any=list(self.arxiv_ids)),
                )
            )

        if self.categories:
            must.append(
                models.FieldCondition(
                    key="categories",
                    match=models.MatchAny(any=list(self.categories)),
                )
            )

        if self.year_min is not None or self.year_max is not None:
            must.append(
                models.FieldCondition(
                    key="published_year",
                    range=models.Range(
                        gte=self.year_min,
                        lte=self.year_max,
                    ),
                )
            )

        return models.Filter(must=must)

    def matches(self, payload):
        """
        Evaluate the same filter in Python.

        Used when Qdrant is unavailable and results come from FAISS, so a
        requested filter is never silently ignored.
        """

        if self.is_empty():
            return True

        if self.arxiv_ids and payload.get("arxiv_id") not in set(self.arxiv_ids):
            return False

        if self.categories and not (
            set(payload.get("categories") or []) & set(self.categories)
        ):
            return False

        if self.year_min is not None or self.year_max is not None:
            year = payload.get("published_year")

            if year is None:
                return False

            if self.year_min is not None and year < self.year_min:
                return False

            if self.year_max is not None and year > self.year_max:
                return False

        return True


# --------------------------------------------------
# Search result
# --------------------------------------------------

@dataclass(frozen=True)
class VectorHit:
    id: object
    score: float          # cosine similarity (higher = more similar)
    payload: dict


def cosine_to_squared_l2(similarity):
    """
    Convert cosine similarity to the squared-L2 distance FAISS reports.

    For unit vectors  ||a-b||^2 = 2 - 2*cos(a,b), so the existing
    ``similarity = 1 - distance / 2`` conversion in rag_service keeps working.
    """

    return 2.0 - 2.0 * float(similarity)


# --------------------------------------------------
# Error translation
# --------------------------------------------------

def _translate(exc):
    """Map any qdrant_client / network exception onto our hierarchy."""

    if isinstance(exc, VectorStoreError):
        return exc

    text = str(exc)
    lowered = text.lower()

    if (
        "not found" in lowered
        or "doesn't exist" in lowered
        or "does not exist" in lowered
    ):
        return CollectionNotFound(text)

    return VectorStoreUnavailable(f"{type(exc).__name__}: {text}")


def _guarded(method):
    def wrapper(self, *args, **kwargs):
        try:
            return method(self, *args, **kwargs)
        except VectorStoreError:
            raise
        except Exception as exc:
            raise _translate(exc) from exc

    wrapper.__name__ = method.__name__
    wrapper.__doc__ = method.__doc__
    return wrapper


# --------------------------------------------------
# Store
# --------------------------------------------------

PAPER_PAYLOAD_INDEXES = {
    "arxiv_id": "keyword",
    "categories": "keyword",
    "primary_category": "keyword",
    "published_year": "integer",
    "update_year": "integer",
}

CHUNK_PAYLOAD_INDEXES = {
    "arxiv_id": "keyword",
    "categories": "keyword",
    "primary_category": "keyword",
    "published_year": "integer",
    "page_number": "integer",
    "section": "keyword",
}


class VectorStore:
    """High-level Qdrant operations used by the application."""

    def __init__(self, client=None, settings=None):
        self.settings = settings or QdrantSettings.from_env()
        self._client = client
        self._client_lock = threading.Lock()

    # ---------- connection ----------

    @property
    def client(self):
        if self._client is None:
            with self._client_lock:
                if self._client is None:
                    self._client = self._make_client(self.settings)
        return self._client

    @staticmethod
    def _make_client(settings):
        from qdrant_client import QdrantClient

        if settings.path:
            return QdrantClient(path=settings.path)

        return QdrantClient(
            url=settings.url,
            api_key=settings.api_key,
            timeout=settings.timeout,
            prefer_grpc=settings.prefer_grpc,
            # Avoid an extra HTTP round trip on construction; connection
            # problems surface on the first real call, where we handle them.
            check_compatibility=False,
        )

    # ---------- health ----------

    def health(self):
        """Never raises.  Returns {'available': bool, ...} for diagnostics."""

        try:
            names = [c.name for c in self.client.get_collections().collections]
            return {"available": True, "collections": names}
        except Exception as exc:
            return {
                "available": False,
                "error": f"{type(exc).__name__}: {exc}",
            }

    # ---------- collection management ----------

    @_guarded
    def collection_exists(self, name):
        return bool(self.client.collection_exists(name))

    @_guarded
    def ensure_collection(
        self,
        name,
        size=EMBEDDING_DIMENSIONS,
        payload_indexes=None,
    ):
        """
        Create the collection if needed and verify it if it exists.

        Raises VectorStoreConfigError when an existing collection has a
        different vector size or distance, instead of silently mixing
        incompatible vectors.
        """

        from qdrant_client import models

        if not self.client.collection_exists(name):
            self.client.create_collection(
                collection_name=name,
                vectors_config=models.VectorParams(
                    size=size,
                    distance=models.Distance.COSINE,
                ),
            )
            log.info("Created Qdrant collection %s (size=%d)", name, size)
        else:
            info = self.collection_info(name)

            if info["size"] != size:
                raise VectorStoreConfigError(
                    f"Collection '{name}' has vector size {info['size']}, "
                    f"expected {size}."
                )

            if str(info["distance"]).lower() != "cosine":
                raise VectorStoreConfigError(
                    f"Collection '{name}' uses distance {info['distance']}, "
                    "expected Cosine."
                )

        for field, schema in (payload_indexes or {}).items():
            self._create_payload_index(name, field, schema)

    def _create_payload_index(self, name, field, schema):
        from qdrant_client import models

        schema_type = {
            "keyword": models.PayloadSchemaType.KEYWORD,
            "integer": models.PayloadSchemaType.INTEGER,
        }[schema]

        try:
            with warnings.catch_warnings():
                # Local (embedded) mode ignores payload indexes and warns.
                warnings.simplefilter("ignore")
                self.client.create_payload_index(
                    collection_name=name,
                    field_name=field,
                    field_schema=schema_type,
                )
        except Exception:
            # Creating an index that already exists is not an error worth
            # failing startup for; filtering still works without it.
            log.debug(
                "Payload index %s.%s not created", name, field,
                exc_info=True,
            )

    @_guarded
    def collection_info(self, name):
        try:
            info = self.client.get_collection(name)
        except Exception as exc:
            raise _translate(exc) from exc

        vectors = info.config.params.vectors

        # Unnamed single-vector collections expose VectorParams directly.
        size = getattr(vectors, "size", None)
        distance = getattr(vectors, "distance", None)

        return {
            "name": name,
            "points_count": info.points_count,
            "size": size,
            "distance": getattr(distance, "value", distance),
        }

    @_guarded
    def delete_collection(self, name):
        self.client.delete_collection(name)

    # ---------- writes ----------

    @_guarded
    def upsert(
        self,
        name,
        ids,
        vectors,
        payloads,
        batch_size=256,
    ):
        """Insert or overwrite points.  Idempotent for the same ids."""

        from qdrant_client import models

        vectors = np.asarray(vectors, dtype="float32")

        if vectors.ndim != 2:
            raise VectorStoreConfigError("vectors must be a 2-D array")

        if not (len(ids) == len(vectors) == len(payloads)):
            raise VectorStoreConfigError(
                "ids, vectors and payloads must have the same length"
            )

        for start in range(0, len(ids), batch_size):
            end = start + batch_size

            points = [
                models.PointStruct(
                    id=point_id,
                    vector=vector.tolist(),
                    payload=payload,
                )
                for point_id, vector, payload in zip(
                    ids[start:end],
                    vectors[start:end],
                    payloads[start:end],
                )
            ]

            self.client.upsert(
                collection_name=name,
                points=points,
                wait=True,
            )

        return len(ids)

    @_guarded
    def delete_by_arxiv_id(self, name, arxiv_id, keep_ids=None):
        """
        Remove the points that belong to one paper.

        ``keep_ids`` are point ids that must survive, so a caller can upsert
        the fresh points first and then delete only the stale ones (there is
        never a moment where the paper has no points).
        """

        from qdrant_client import models

        must_not = []

        if keep_ids:
            must_not.append(
                models.HasIdCondition(has_id=list(keep_ids))
            )

        self.client.delete(
            collection_name=name,
            points_selector=models.FilterSelector(
                filter=models.Filter(
                    must=[
                        models.FieldCondition(
                            key="arxiv_id",
                            match=models.MatchValue(value=arxiv_id),
                        )
                    ],
                    must_not=must_not or None,
                )
            ),
            wait=True,
        )

    # ---------- reads ----------

    @_guarded
    def search(
        self,
        name,
        vector,
        top_k=10,
        filters=None,
        exact=None,
        score_threshold=None,
    ):
        """
        Nearest-neighbour search.  Returns ``list[VectorHit]``, best first.

        ``score`` is cosine similarity.
        """

        from qdrant_client import models

        vector = np.asarray(vector, dtype="float32").reshape(-1)

        use_exact = self.settings.exact if exact is None else exact

        response = self.client.query_points(
            collection_name=name,
            query=vector.tolist(),
            limit=int(top_k),
            query_filter=filters.to_qdrant() if filters else None,
            search_params=(
                models.SearchParams(exact=True) if use_exact else None
            ),
            score_threshold=score_threshold,
            with_payload=True,
        )

        return [
            VectorHit(
                id=point.id,
                score=float(point.score),
                payload=dict(point.payload or {}),
            )
            for point in response.points
        ]

    @_guarded
    def count(self, name, filters=None):
        result = self.client.count(
            collection_name=name,
            count_filter=filters.to_qdrant() if filters else None,
            exact=True,
        )
        return int(result.count)

    @_guarded
    def distinct_arxiv_ids(self, name, batch=1000):
        """Distinct ``arxiv_id`` values present in a collection."""

        seen = set()
        offset = None

        while True:
            points, offset = self.client.scroll(
                collection_name=name,
                limit=batch,
                offset=offset,
                with_payload=["arxiv_id"],
                with_vectors=False,
            )

            for point in points:
                arxiv_id = (point.payload or {}).get("arxiv_id")
                if arxiv_id:
                    seen.add(arxiv_id)

            if offset is None:
                return seen

    @_guarded
    def retrieve_vectors(self, name, ids):
        """Fetch stored vectors by point id: ``{point_id: np.ndarray}``."""

        points = self.client.retrieve(
            collection_name=name,
            ids=list(ids),
            with_vectors=True,
            with_payload=False,
        )

        return {
            str(point.id): np.asarray(point.vector, dtype="float32")
            for point in points
        }


# --------------------------------------------------
# Process-wide singleton
# --------------------------------------------------

_store = None
_store_lock = threading.Lock()


def get_store():
    """Lazily create the shared VectorStore from environment variables."""

    global _store

    if _store is None:
        with _store_lock:
            if _store is None:
                _store = VectorStore()

    return _store


def reset_store(store=None):
    """Replace (or clear) the shared store.  Mainly for tests."""

    global _store

    with _store_lock:
        _store = store