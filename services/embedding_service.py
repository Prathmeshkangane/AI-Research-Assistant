"""
Embedding helpers shared by the offline scripts.

Why this module exists
----------------------
The 10,000 papers that were embedded first used exactly this recipe
(see ``scripts/rebuild_embeddings.py``):

    text   = "Title: <title>. Categories: <categories>. Abstract: <abstract>"
    model  = BAAI/bge-small-en-v1.5  (no document prefix)
    output = float32, L2-normalised, 384 dimensions

New vectors MUST be produced the same way, otherwise the FAISS index would
contain two incompatible "vector spaces".  ``build_document_text`` is therefore
the single place that defines the text, and ``encode_documents`` defaults to
fp32 (fp16 is opt-in because it changes vectors by ~1e-3).

GPU use
-------
``resolve_device("auto")`` picks CUDA when PyTorch can see it.  Batches that
run out of GPU memory are retried with half the batch size, so a 4-6 GB
RTX 3050 does not crash on long abstracts.
"""

from __future__ import annotations

import logging
import time
from typing import Callable, Optional, Sequence

import numpy as np

log = logging.getLogger(__name__)

DEFAULT_MODEL = "BAAI/bge-small-en-v1.5"
EMBEDDING_DIMENSIONS = 384


def clean(text):
    """Collapse whitespace (identical to the helper in rebuild_embeddings.py)."""
    return " ".join((text or "").split())


def build_document_text(title, categories, abstract, prefix=""):
    prefix = f"{prefix} " if prefix else ""
    return (
        f"{prefix}Title: {clean(title)}. "
        f"Categories: {clean(categories)}. "
        f"Abstract: {clean(abstract)}"
    )


# --------------------------------------------------
# Device handling
# --------------------------------------------------

def resolve_device(requested: Optional[str] = "auto") -> str:
    """``auto`` -> ``cuda`` when available, else ``cpu``.  Explicit values win."""

    requested = (requested or "auto").lower()

    if requested != "auto":
        return requested

    try:
        import torch

        return "cuda" if torch.cuda.is_available() else "cpu"
    except Exception:                    # torch missing or broken
        return "cpu"


def gpu_info() -> dict:
    """Never raises.  Describes the CUDA device (or why there is none)."""

    try:
        import torch
    except Exception as exc:
        return {"cuda": False, "reason": f"torch not importable: {exc}"}

    if not torch.cuda.is_available():
        return {"cuda": False, "reason": "torch.cuda.is_available() is False"}

    props = torch.cuda.get_device_properties(0)

    return {
        "cuda": True,
        "name": props.name,
        "total_memory_mb": round(props.total_memory / 1024 ** 2),
        "allocated_mb": round(torch.cuda.memory_allocated(0) / 1024 ** 2, 1),
        "reserved_mb": round(torch.cuda.memory_reserved(0) / 1024 ** 2, 1),
        "torch_cuda": torch.version.cuda,
    }


def load_encoder(model_name=DEFAULT_MODEL, device="auto", fp16=False):
    from sentence_transformers import SentenceTransformer

    device = resolve_device(device)
    model = SentenceTransformer(model_name, device=device)

    if fp16 and device.startswith("cuda"):
        model.half()

    log.info("Loaded %s on %s (fp16=%s)", model_name, device, fp16)

    return model


# --------------------------------------------------
# Encoding with OOM back-off
# --------------------------------------------------

def _is_oom(exc) -> bool:
    text = str(exc).lower()
    return "out of memory" in text or "cuda error" in text and "memory" in text


def _free_gpu_cache():
    try:
        import torch

        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    except Exception:
        pass


def encode_documents(
    model,
    texts: Sequence[str],
    batch_size: int = 64,
    normalize: bool = True,
    min_batch_size: int = 4,
    progress: bool = False,
) -> np.ndarray:
    """
    Encode ``texts`` and return a float32 array ``(len(texts), dim)``.

    On a CUDA out-of-memory error the batch size is halved and the same
    texts are retried (down to ``min_batch_size``), so one long abstract
    cannot abort a multi-minute run.
    """

    if not texts:
        return np.zeros((0, EMBEDDING_DIMENSIONS), dtype="float32")

    size = max(int(batch_size), 1)

    while True:
        try:
            vectors = model.encode(
                list(texts),
                batch_size=size,
                normalize_embeddings=normalize,
                convert_to_numpy=True,
                show_progress_bar=progress,
            )

            return np.asarray(vectors, dtype="float32")

        except RuntimeError as exc:
            if not _is_oom(exc) or size <= min_batch_size:
                raise

            _free_gpu_cache()
            size = max(size // 2, min_batch_size)

            log.warning("CUDA out of memory; retrying with batch_size=%d", size)


def encode_in_shards(
    model,
    texts: Sequence[str],
    shard_size: int,
    batch_size: int,
    on_shard: Optional[Callable[[int, np.ndarray], None]] = None,
    start_shard: int = 0,
):
    """
    Encode in shards so progress can be checkpointed.

    ``on_shard(shard_number, vectors)`` is called after every shard.
    Shards before ``start_shard`` are skipped (resume support).
    Yields ``(shard_number, vectors, seconds)``.
    """

    total = (len(texts) + shard_size - 1) // shard_size

    for number in range(start_shard, total):
        chunk = texts[number * shard_size:(number + 1) * shard_size]

        started = time.perf_counter()
        vectors = encode_documents(model, chunk, batch_size=batch_size)
        seconds = time.perf_counter() - started

        if on_shard:
            on_shard(number, vectors)

        yield number, vectors, seconds
