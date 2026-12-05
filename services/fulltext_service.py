import logging
import os
import threading

from concurrent.futures import ThreadPoolExecutor
from datetime import datetime
from urllib.request import Request, urlopen
from urllib.parse import quote

import faiss
import fitz
import numpy as np

from flask import current_app

from models import db
from models.paper import Paper
from models.paper_chunk import PaperChunk, PaperIndexStatus

from services import semantic_search
from services import qdrant_retrieval


log = logging.getLogger(__name__)


# --------------------------------------------------
# Configuration
# --------------------------------------------------

EMBEDDINGS_DIR = os.getenv(
    "EMBEDDINGS_DIR",
    "embeddings",
)

FULLTEXT_INDEX_PATH = os.path.join(
    EMBEDDINGS_DIR,
    "fulltext.index",
)

PDF_CACHE_DIR = os.path.join(
    "datasets",
    "pdfs",
)

CHUNK_SIZE = 3500
CHUNK_OVERLAP = 400

MAX_PDF_SIZE = 30 * 1024 * 1024

DOCUMENT_BATCH_SIZE = 32
DEFAULT_RESULT_COUNT = 8

os.makedirs(EMBEDDINGS_DIR, exist_ok=True)
os.makedirs(PDF_CACHE_DIR, exist_ok=True)


# --------------------------------------------------
# Thread management
# --------------------------------------------------

_executor = ThreadPoolExecutor(
    max_workers=2,
    thread_name_prefix="paper-index",
)

_paper_locks = {}
_paper_locks_guard = threading.Lock()

_index_lock = threading.RLock()

_fulltext_index = None


def get_paper_lock(paper_id):
    with _paper_locks_guard:
        if paper_id not in _paper_locks:
            _paper_locks[paper_id] = threading.Lock()

        return _paper_locks[paper_id]


# --------------------------------------------------
# FAISS index
# --------------------------------------------------

def create_empty_index():
    dimension = int(semantic_search.index.d)

    return faiss.IndexIDMap2(
        faiss.IndexFlatL2(dimension)
    )


def load_fulltext_index():
    global _fulltext_index

    with _index_lock:

        if _fulltext_index is not None:
            return _fulltext_index

        if os.path.exists(FULLTEXT_INDEX_PATH):

            try:
                loaded = faiss.read_index(
                    FULLTEXT_INDEX_PATH
                )

                expected_dimension = int(
                    semantic_search.index.d
                )

                if loaded.d != expected_dimension:
                    raise ValueError(
                        "Full-text index dimension does not match "
                        "the metadata embedding model."
                    )

                if not isinstance(
                    loaded,
                    faiss.IndexIDMap2,
                ):
                    raise ValueError(
                        "Unexpected full-text FAISS index type."
                    )

                _fulltext_index = loaded

                log.info(
                    "Loaded full-text FAISS index: %d vectors",
                    loaded.ntotal,
                )

            except Exception:
                log.exception(
                    "Could not load full-text index. "
                    "A new index will be created."
                )

                _fulltext_index = create_empty_index()

        else:
            _fulltext_index = create_empty_index()

        return _fulltext_index


def save_fulltext_index():
    index = load_fulltext_index()

    temporary_path = FULLTEXT_INDEX_PATH + ".tmp"

    faiss.write_index(
        index,
        temporary_path,
    )

    os.replace(
        temporary_path,
        FULLTEXT_INDEX_PATH,
    )


# --------------------------------------------------
# Embeddings
# --------------------------------------------------

def encode_documents(texts):
    """
    Encode document chunks using exactly the same
    model and backend as the existing metadata index.

    Documents do not receive a query prefix.
    """

    if not texts:
        return np.empty(
            (0, semantic_search.index.d),
            dtype="float32",
        )

    model = semantic_search.model
    backend = semantic_search.BACKEND

    vectors = []

    for start in range(
        0,
        len(texts),
        DOCUMENT_BATCH_SIZE,
    ):

        batch = texts[
            start:start + DOCUMENT_BATCH_SIZE
        ]

        if backend == "onnx":

            batch_vectors = np.asarray(
                list(model.embed(batch)),
                dtype="float32",
            )

        else:

            batch_vectors = model.encode(
                batch,
                show_progress_bar=False,
                convert_to_numpy=True,
                normalize_embeddings=True,
            ).astype("float32")

        batch_vectors = np.asarray(
            batch_vectors,
            dtype="float32",
        )

        norms = np.linalg.norm(
            batch_vectors,
            axis=1,
            keepdims=True,
        )

        batch_vectors = batch_vectors / np.maximum(
            norms,
            1e-12,
        )

        vectors.append(batch_vectors)

    return np.vstack(vectors).astype("float32")



def add_chunks_to_index(chunks):
    if not chunks:
        return

    with _index_lock:

        index = load_fulltext_index()

        existing_ids = set(
            faiss.vector_to_array(
                index.id_map
            ).tolist()
        )

        new_chunks = [
            chunk
            for chunk in chunks
            if chunk.id not in existing_ids
        ]

        if not new_chunks:
            return

        texts = [
            chunk.content
            for chunk in new_chunks
        ]

        vectors = encode_documents(texts)

        vector_ids = np.asarray(
            [chunk.id for chunk in new_chunks],
            dtype="int64",
        )

        index.add_with_ids(
            vectors,
            vector_ids,
        )

        save_fulltext_index()

    log.info(
        "Added %d chunks to full-text index",
        len(new_chunks),
    )

    # Optional mirror into Qdrant. Done after the index lock is released
    # and never raises: FAISS + MySQL remain the source of truth.
    qdrant_retrieval.dual_write_chunks(
        new_chunks,
        vectors,
    )


# --------------------------------------------------
# PDF download
# --------------------------------------------------

def pdf_cache_path(paper_id):
    safe_id = paper_id.replace("/", "_")

    return os.path.join(
        PDF_CACHE_DIR,
        f"{safe_id}.pdf",
    )


def download_pdf(paper_id):
    """
    Download an arXiv PDF only when it is not
    already present in the local cache.
    """

    path = pdf_cache_path(paper_id)

    if os.path.exists(path):

        with open(path, "rb") as file:
            signature = file.read(5)

        if signature == b"%PDF-":
            return path

        os.remove(path)

    encoded_id = quote(
        paper_id,
        safe="/.",
    )

    url = (
        f"https://arxiv.org/pdf/{encoded_id}"
    )

    request = Request(
        url,
        headers={
            "User-Agent": (
                "AIResearchAssistant/1.0 "
                "(academic research application)"
            ),
        },
    )

    log.info(
        "Downloading arXiv PDF: %s",
        paper_id,
    )

    with urlopen(
        request,
        timeout=45,
    ) as response:

        pdf_bytes = response.read(
            MAX_PDF_SIZE + 1
        )

    if len(pdf_bytes) > MAX_PDF_SIZE:
        raise ValueError(
            "PDF exceeds the 30 MB download limit."
        )

    if not pdf_bytes.startswith(b"%PDF-"):
        raise ValueError(
            "The downloaded file is not a valid PDF."
        )

    temporary_path = path + ".tmp"

    with open(
        temporary_path,
        "wb",
    ) as file:
        file.write(pdf_bytes)

    os.replace(
        temporary_path,
        path,
    )

    return path


# --------------------------------------------------
# PDF text extraction
# --------------------------------------------------

def extract_pdf_pages(pdf_path):
    pages = []

    with fitz.open(pdf_path) as document:

        for page_number, page in enumerate(
            document,
            start=1,
        ):

            text = page.get_text("text")

            text = " ".join(
                (text or "").split()
            )

            if text:
                pages.append(
                    (page_number, text)
                )

    return pages


# --------------------------------------------------
# Chunking
# --------------------------------------------------

def split_page_into_chunks(
    text,
    page_number,
    first_chunk_index,
):
    chunks = []

    text = " ".join(
        (text or "").split()
    )

    start = 0
    chunk_index = first_chunk_index

    while start < len(text):

        end = min(
            start + CHUNK_SIZE,
            len(text),
        )

        if end < len(text):

            boundary = text.rfind(
                " ",
                start,
                end,
            )

            if boundary > start:
                end = boundary

        content = text[start:end].strip()

        if content:

            chunks.append(
                PaperChunk(
                    chunk_index=chunk_index,
                    page_number=page_number,
                    content=content,
                )
            )

            chunk_index += 1

        if end >= len(text):
            break

        start = max(
            end - CHUNK_OVERLAP,
            start + 1,
        )

    return chunks, chunk_index


def build_paper_chunks(paper_id, pages):
    all_chunks = []
    chunk_index = 0

    for page_number, page_text in pages:

        chunks, chunk_index = split_page_into_chunks(
            page_text,
            page_number,
            chunk_index,
        )

        for chunk in chunks:
            chunk.paper_id = paper_id

        all_chunks.extend(chunks)

    return all_chunks


# --------------------------------------------------
# Paper indexing
# --------------------------------------------------

def mark_index_status(
    paper_id,
    status,
    error=None,
):
    record = PaperIndexStatus.query.get(
        paper_id
    )

    if record is None:

        record = PaperIndexStatus(
            paper_id=paper_id,
        )

        db.session.add(record)

    record.status = status
    record.error = error
    record.updated_at = datetime.utcnow()

    if status == "indexed":
        record.indexed_at = datetime.utcnow()

    db.session.commit()


def ensure_paper_indexed(
    app,
    paper_id,
):
    """
    Index one paper.

    Uses a per-paper lock to avoid duplicate work
    inside the same application process.
    """

    with get_paper_lock(paper_id):

        with app.app_context():

            try:

                status = PaperIndexStatus.query.get(
                    paper_id
                )

                existing_count = PaperChunk.query.filter_by(
                    paper_id=paper_id
                ).count()

                if (
                    status
                    and status.status == "indexed"
                    and existing_count > 0
                ):

                    return True

                paper = Paper.query.get(paper_id)

                if paper is None:
                    raise ValueError(
                        f"Paper not found: {paper_id}"
                    )

                mark_index_status(
                    paper_id,
                    "indexing",
                )

                pdf_path = download_pdf(
                    paper_id
                )

                pages = extract_pdf_pages(
                    pdf_path
                )

                if not pages:
                    raise ValueError(
                        "No extractable text found in the PDF. "
                        "It may be scanned or image-only."
                    )

                chunks = build_paper_chunks(
                    paper_id,
                    pages,
                )

                if not chunks:
                    raise ValueError(
                        "No text chunks could be created."
                    )

                # Remove previous partial/failed chunks.
                PaperChunk.query.filter_by(
                    paper_id=paper_id
                ).delete(
                    synchronize_session=False
                )

                db.session.add_all(chunks)
                db.session.commit()

                saved_chunks = PaperChunk.query.filter_by(
                    paper_id=paper_id
                ).order_by(
                    PaperChunk.chunk_index
                ).all()

                add_chunks_to_index(
                    saved_chunks
                )

                mark_index_status(
                    paper_id,
                    "indexed",
                )

                log.info(
                    "Indexed paper %s: %d pages, %d chunks",
                    paper_id,
                    len(pages),
                    len(saved_chunks),
                )

                return True

            except Exception as exc:

                db.session.rollback()

                log.exception(
                    "Full-text indexing failed for %s",
                    paper_id,
                )

                try:
                    mark_index_status(
                        paper_id,
                        "failed",
                        str(exc)[:4000],
                    )

                except Exception:
                    db.session.rollback()

                return False

            finally:
                db.session.remove()


# --------------------------------------------------
# Background indexing
# --------------------------------------------------

def schedule_paper_indexing(
    app,
    paper_id,
):
    """
    Start indexing without blocking the paper page.
    """

    _executor.submit(
        ensure_paper_indexed,
        app,
        paper_id,
    )


# --------------------------------------------------
# Recover chunks missing from the FAISS index
# --------------------------------------------------


def sync_missing_chunks():
    """
    Recover database chunks missing from FAISS.
    The second ID check happens under the index lock
    to prevent duplicate additions during concurrent indexing.
    """

    database_chunks = PaperChunk.query.with_entities(
        PaperChunk.id,
        PaperChunk.content,
    ).all()

    if not database_chunks:
        return

    with _index_lock:

        index = load_fulltext_index()

        indexed_ids = set(
            faiss.vector_to_array(
                index.id_map
            ).tolist()
        )

        missing = [
            row
            for row in database_chunks
            if row.id not in indexed_ids
        ]

        if not missing:
            return

        log.info(
            "Recovering %d chunks missing from FAISS",
            len(missing),
        )

        texts = [
            row.content
            for row in missing
        ]

        vectors = encode_documents(texts)

        ids = np.asarray(
            [row.id for row in missing],
            dtype="int64",
        )

        index.add_with_ids(
            vectors,
            ids,
        )

        save_fulltext_index()



# --------------------------------------------------
# Full-text retrieval
# --------------------------------------------------

def search_fulltext(
    question,
    paper_ids,
    top_k=DEFAULT_RESULT_COUNT,
):

    if not paper_ids:
        return []

    # Qdrant first when selected (RAG_VECTOR_BACKEND=qdrant). Chunk text is
    # still loaded from MySQL, so the result shape is identical to FAISS.
    # None means "Qdrant could not answer" -> fall through to FAISS.
    if qdrant_retrieval.use_qdrant():

        qdrant_hits = qdrant_retrieval.search_chunks(
            question,
            paper_ids,
            top_k,
        )

        if qdrant_hits:

            rows = PaperChunk.query.filter(
                PaperChunk.id.in_(
                    [chunk_id for chunk_id, _ in qdrant_hits]
                )
            ).all()

            by_id = {
                row.id: row
                for row in rows
            }

            selected = [
                (by_id[chunk_id], distance)
                for chunk_id, distance in qdrant_hits
                if chunk_id in by_id
            ]

            if selected:
                return selected[:top_k]

    # Recover any chunks saved in MySQL but missing
    # from the persisted FAISS index.
    sync_missing_chunks()

    query = semantic_search.encode_query(question)

    with _index_lock:

        index = load_fulltext_index()

        total = index.ntotal

        if total == 0:
            return []

        result_count = min(
            max(top_k * 20, 100),
            total,
        )

        selected = []

        candidate_ids = set(paper_ids)

        while True:

            distances, indices = index.search(
                query,
                result_count,
            )

            vector_ids = [
                int(vector_id)
                for vector_id in indices[0]
                if vector_id != -1
            ]

            if not vector_ids:
                break

            rows = PaperChunk.query.filter(
                PaperChunk.id.in_(vector_ids),
                PaperChunk.paper_id.in_(candidate_ids),
            ).all()

            by_id = {
                row.id: row
                for row in rows
            }

            selected = [
                (
                    by_id[vector_id],
                    float(distance),
                )
                for vector_id, distance in zip(
                    indices[0],
                    distances[0],
                )
                if (
                    vector_id != -1
                    and int(vector_id) in by_id
                )
            ]

            if (
                len(selected) >= top_k
                or result_count >= total
            ):
                break

            result_count = min(
                result_count * 2,
                total,
            )

    selected.sort(
        key=lambda item: item[1]
    )

    return selected[:top_k]