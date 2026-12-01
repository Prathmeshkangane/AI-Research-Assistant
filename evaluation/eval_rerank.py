
"""
eval_rerank.py

Compare:
1. BGE + FAISS semantic search
2. BM25
3. Hybrid RRF
4. Hybrid RRF + CrossEncoder reranking

Run from project root:
python evaluation/eval_rerank.py
"""

import argparse
import json
import sys
from pathlib import Path

import numpy as np
from rank_bm25 import BM25Okapi
from sentence_transformers import CrossEncoder


# --------------------------------------------------
# PATHS AND EXISTING EVALUATION FUNCTIONS
# --------------------------------------------------

ROOT = Path(__file__).resolve().parent.parent
EVALUATION_DIR = Path(__file__).resolve().parent
RESULTS_DIR = EVALUATION_DIR / "results"

sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(EVALUATION_DIR))

import eval_retrieval as base


# --------------------------------------------------
# METRICS
# --------------------------------------------------

def calculate_metrics(rankings, rows, ks=(1, 3, 5, 10)):
    total = len(rows)

    if total == 0:
        return {}

    results = {}

    for k in ks:
        hits = 0

        for ranking, row in zip(rankings, rows):
            gold_id = row["paper_id"]

            if gold_id in ranking[:k]:
                hits += 1

        results[f"Recall@{k}"] = round(hits / total, 3)

    reciprocal_ranks = []

    for ranking, row in zip(rankings, rows):
        gold_id = row["paper_id"]

        if gold_id in ranking[:10]:
            rank = ranking.index(gold_id) + 1
            reciprocal_ranks.append(1 / rank)
        else:
            reciprocal_ranks.append(0)

    results["MRR@10"] = round(
        sum(reciprocal_ranks) / total, 3
    )

    return results


def calculate_candidate_recall(candidate_lists, rows):
    total = len(rows)

    if total == 0:
        return 0

    hits = sum(
        1 for candidates, row in zip(candidate_lists, rows)
        if row["paper_id"] in candidates
    )

    return round(hits / total, 3)


def get_rank(ranking, gold_id):
    if gold_id in ranking:
        return ranking.index(gold_id) + 1

    return None


# --------------------------------------------------
# MAIN EVALUATION
# --------------------------------------------------

def main():

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--eval_set",
        default=str(EVALUATION_DIR / "eval_set.json")
    )

    parser.add_argument(
        "--model",
        default="cross-encoder/ms-marco-MiniLM-L-6-v2"
    )

    parser.add_argument(
        "--depth",
        type=int,
        default=50
    )

    parser.add_argument(
        "--candidate_k",
        type=int,
        default=30
    )

    parser.add_argument(
        "--batch_size",
        type=int,
        default=8
    )

    args = parser.parse_args()

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)

    # ----------------------------------------------
    # 1. LOAD TEST QUESTIONS
    # ----------------------------------------------

    print("\nLoading evaluation questions...")

    with open(args.eval_set, encoding="utf-8") as f:
        rows = json.load(f)

    for row in rows:
        row.setdefault("style", "legacy")

    print(f"Questions loaded: {len(rows)}")

    # ----------------------------------------------
    # 2. LOAD PAPERS FROM DATABASE
    # ----------------------------------------------

    print("\nLoading papers from database...")

    with base.app.app_context():
        papers = base.load_papers()

    paper_ids = [paper["id"] for paper in papers]

    paper_by_id = {
        paper["id"]: paper
        for paper in papers
    }

    print(f"Papers loaded: {len(papers)}")

    # ----------------------------------------------
    # 3. PREPARE BM25
    # ----------------------------------------------

    print("\nPreparing BM25 index...")

    tokenized_papers = [
        base.tok(
            (paper.get("title") or "") + " " +
            (paper.get("abstract") or "")
        )
        for paper in papers
    ]

    bm25 = BM25Okapi(tokenized_papers)

    # ----------------------------------------------
    # 4. LOAD CROSS ENCODER
    # ----------------------------------------------

    print("\nLoading CrossEncoder...")

    reranker = CrossEncoder(
        args.model,
        max_length=512
    )

    print("CrossEncoder device:", reranker.device)

    # ----------------------------------------------
    # 5. RETRIEVE SEMANTIC AND BM25 RESULTS
    # ----------------------------------------------

    semantic_rankings = []
    bm25_rankings = []

    print("\nRunning semantic search and BM25...")

    for i, row in enumerate(rows, start=1):

        query = row["query"]

        # BGE + FAISS
        semantic_results = base.semantic_search(
            query,
            args.depth
        )

        semantic_rankings.append(semantic_results)

        # BM25
        bm25_results = bm25.get_top_n(
            base.tok(query),
            paper_ids,
            n=args.depth
        )

        bm25_rankings.append(bm25_results)

        if i % 10 == 0 or i == len(rows):
            print(f"Retrieved {i}/{len(rows)} questions")

    # ----------------------------------------------
    # 6. HYBRID RRF
    # ----------------------------------------------

    print("\nCombining results using RRF...")

    hybrid_rankings = []

    for semantic, lexical in zip(
        semantic_rankings,
        bm25_rankings
    ):

        combined = base.rrf(
            semantic,
            lexical,
            depth=args.depth
        )

        hybrid_rankings.append(combined)

    # ----------------------------------------------
    # 7. SELECT CROSS ENCODER CANDIDATES
    # ----------------------------------------------

    print(
        f"\nSelecting top {args.candidate_k} hybrid candidates "
        "for reranking..."
    )

    candidate_lists = [
        ranking[:args.candidate_k]
        for ranking in hybrid_rankings
    ]

    # ----------------------------------------------
    # 8. CROSS ENCODER RERANKING
    # ----------------------------------------------

    print("\nPreparing query-document pairs...")

    pairs = []
    pair_positions = []

    for query_index, (row, candidates) in enumerate(
        zip(rows, candidate_lists)
    ):

        query = row["query"]

        for paper_id in candidates:

            paper = paper_by_id.get(paper_id)

            if paper is None:
                continue

            document = (
                (paper.get("title") or "") +
                "\n" +
                (paper.get("abstract") or "")
            )

            pairs.append((query, document))
            pair_positions.append((query_index, paper_id))

    print(f"Total query-document pairs: {len(pairs)}")

    print("\nScoring candidates with CrossEncoder...")
    print("This may take several minutes.")

    scores = reranker.predict(
        pairs,
        batch_size=args.batch_size,
        show_progress_bar=True,
        convert_to_numpy=True
    )

    # ----------------------------------------------
    # 9. SORT CANDIDATES BY CROSS ENCODER SCORE
    # ----------------------------------------------

    scores_by_query = [
        [] for _ in rows
    ]

    for (query_index, paper_id), score in zip(
        pair_positions,
        scores
    ):

        scores_by_query[query_index].append(
            (paper_id, float(np.asarray(score).reshape(-1)[0]))
        )

    reranked_rankings = []

    for query_scores in scores_by_query:

        query_scores.sort(
            key=lambda item: item[1],
            reverse=True
        )

        reranked_rankings.append([
            paper_id
            for paper_id, score in query_scores
        ])

    # ----------------------------------------------
    # 10. CALCULATE METRICS
    # ----------------------------------------------

    print("\nCalculating evaluation metrics...")

    methods = {
        "semantic": semantic_rankings,
        "bm25": bm25_rankings,
        "hybrid_rrf": hybrid_rankings,
        "hybrid_rrf_crossencoder": reranked_rankings
    }

    results = {
        "metadata": {
            "questions": len(rows),
            "papers": len(papers),
            "reranker_model": args.model,
            "candidate_k": args.candidate_k,
            "retrieval_depth": args.depth,
            "batch_size": args.batch_size
        },
        "overall": {},
        "by_query_style": {}
    }

    for method_name, rankings in methods.items():

        results["overall"][method_name] = (
            calculate_metrics(rankings, rows)
        )

    results["overall"]["hybrid_candidate_recall"] = (
        calculate_candidate_recall(candidate_lists, rows)
    )

    # ----------------------------------------------
    # 11. METRICS BY QUERY STYLE
    # ----------------------------------------------

    styles = sorted(set(
        row["style"] for row in rows
    ))

    for style in styles:

        indexes = [
            i for i, row in enumerate(rows)
            if row["style"] == style
        ]

        style_rows = [rows[i] for i in indexes]

        results["by_query_style"][style] = {}

        for method_name, rankings in methods.items():

            style_rankings = [
                rankings[i] for i in indexes
            ]

            results["by_query_style"][style][method_name] = (
                calculate_metrics(style_rankings, style_rows)
            )

    # ----------------------------------------------
    # 12. SAVE FAILED RERANKING EXAMPLES
    # ----------------------------------------------

    failures = []

    for i, row in enumerate(rows):

        gold_id = row["paper_id"]

        semantic_rank = get_rank(
            semantic_rankings[i], gold_id
        )

        hybrid_rank = get_rank(
            hybrid_rankings[i], gold_id
        )

        reranked_rank = get_rank(
            reranked_rankings[i], gold_id
        )

        if reranked_rank is None or reranked_rank > 10:

            failures.append({
                "query": row["query"],
                "style": row["style"],
                "gold_paper_id": gold_id,
                "gold_title": paper_by_id.get(
                    gold_id, {}
                ).get("title"),
                "semantic_rank": semantic_rank,
                "hybrid_rank": hybrid_rank,
                "reranked_rank": reranked_rank,
                "reranked_top3": [
                    paper_by_id.get(pid, {}).get("title")
                    for pid in reranked_rankings[i][:3]
                ]
            })

    # ----------------------------------------------
    # 13. SAVE RESULTS
    # ----------------------------------------------

    results_path = RESULTS_DIR / "results_rerank.json"
    failures_path = RESULTS_DIR / "failures_rerank.json"

    with open(results_path, "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2, ensure_ascii=False)

    with open(failures_path, "w", encoding="utf-8") as f:
        json.dump(failures, f, indent=2, ensure_ascii=False)

    # ----------------------------------------------
    # 14. DISPLAY RESULTS
    # ----------------------------------------------

    print("\n" + "=" * 65)
    print("RETRIEVAL AND RERANKING RESULTS")
    print("=" * 65)

    for method_name, metrics in results["overall"].items():

        if not isinstance(metrics, dict):
            continue

        print(f"\n{method_name}")

        for metric, value in metrics.items():
            print(f"  {metric}: {value}")

    print(
        "\nHybrid candidate Recall@30:",
        results["overall"]["hybrid_candidate_recall"]
    )

    print("\nResults saved to:")
    print(results_path)

    print("\nFailure examples saved to:")
    print(failures_path)

    print("\nEvaluation completed successfully.")


if __name__ == "__main__":
    main()
