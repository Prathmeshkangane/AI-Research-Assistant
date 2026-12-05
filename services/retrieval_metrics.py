"""
Retrieval metrics shared by the new (Qdrant / MLflow / RAGAS) evaluations.

Pure Python, no project imports, so it is trivially testable.

Each query has ONE relevant paper (the gold ``paper_id`` from
evaluation/eval_set.json), so:

    Recall@K    = fraction of queries whose gold paper is in the top K
    Precision@K = Recall@K / K       (at most one relevant item exists)
    MRR@K       = mean of 1/rank of the gold paper (0 if beyond K)
    NDCG@K      = mean of 1/log2(rank+1) (ideal DCG is 1 for one relevant doc)

NOTE: the original ``eval_retrieval.score()`` reports Precision@K as a SUM
over queries instead of a mean (hence values such as 85.0 in
results_baseline.json).  Recall and MRR there are correct and comparable
with the numbers produced here; Precision here is the correct mean.
"""

import math
import statistics


def rank_of(ranking, gold_id):
    """1-based rank of ``gold_id`` in ``ranking`` or None."""

    try:
        return list(ranking).index(gold_id) + 1
    except ValueError:
        return None


def score_rankings(rank_lists, gold, ks=(1, 3, 5, 10)):
    """Recall@K, Precision@K, MRR@max(K), NDCG@max(K) over all queries."""

    if len(rank_lists) != len(gold):
        raise ValueError("rank_lists and gold must have the same length")

    n = len(gold)

    if n == 0:
        return {}

    ranks = [rank_of(r, g) for r, g in zip(rank_lists, gold)]

    out = {}

    for k in ks:
        hits = sum(1 for rank in ranks if rank is not None and rank <= k)
        out[f"Recall@{k}"] = round(hits / n, 3)
        out[f"Precision@{k}"] = round(hits / n / k, 3)

    top = max(ks)

    out[f"MRR@{top}"] = round(
        sum(1 / r for r in ranks if r is not None and r <= top) / n, 3
    )

    out[f"NDCG@{top}"] = round(
        sum(
            1 / math.log2(r + 1)
            for r in ranks
            if r is not None and r <= top
        ) / n,
        3,
    )

    return out


def percentile(values, p):
    ordered = sorted(values)

    if not ordered:
        return None

    return ordered[min(len(ordered) - 1, int(round(p / 100 * (len(ordered) - 1))))]


def latency_summary(milliseconds):
    if not milliseconds:
        return {}

    return {
        "p50": round(statistics.median(milliseconds), 3),
        "p95": round(percentile(milliseconds, 95), 3),
        "mean": round(statistics.fmean(milliseconds), 3),
    }


def overlap_at_k(ranking_a, ranking_b, k):
    """Share of the top-k of A that also appears in the top-k of B."""

    a, b = list(ranking_a)[:k], set(list(ranking_b)[:k])

    return len([x for x in a if x in b]) / k if k else 0.0


def parity_summary(rank_lists_a, rank_lists_b, ks=(1, 5, 10)):
    """How closely two retrieval backends agree, averaged over queries."""

    n = len(rank_lists_a)

    if n == 0:
        return {}

    out = {
        f"mean_overlap@{k}": round(
            sum(overlap_at_k(a, b, k) for a, b in zip(rank_lists_a, rank_lists_b)) / n,
            4,
        )
        for k in ks
    }

    out["top1_agreement"] = round(
        sum(
            1
            for a, b in zip(rank_lists_a, rank_lists_b)
            if a and b and a[0] == b[0]
        ) / n,
        4,
    )

    return out


def aggregate_chunk_hits(hits):
    """
    Turn ranked chunk hits into a ranked list of papers.

    ``hits`` is ``[(arxiv_id, score), ...]`` best first.  A paper is ranked
    by its best chunk (max-score aggregation); order of first appearance is
    kept, which equals best-chunk order because hits are sorted.
    """

    seen = []
    taken = set()

    for arxiv_id, _score in hits:
        if arxiv_id not in taken:
            taken.add(arxiv_id)
            seen.append(arxiv_id)

    return seen