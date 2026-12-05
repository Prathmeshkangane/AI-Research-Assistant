"""
RAG evaluation harness: retrieval metrics + RAGAS + DeepEval (Phase 3).

It EXTENDS the existing 141-query evaluation set (evaluation/eval_set.json,
one gold paper per query) and reuses evaluation/retrieval_metrics.py.

Stages (run from the project root; every stage is resumable):

  1. retrieval   no LLM.  Recall@K, MRR, NDCG, latency for every retrieval
                 configuration over ALL queries.
                     python evaluation/rag_eval.py retrieval
                     python evaluation/rag_eval.py retrieval --configs faiss-dense,hybrid-faiss,hybrid-qdrant

  2. generate    runs the real RAG pipeline (Gemini) on a sample of queries,
                 stores answer + contexts + timings.  Stops cleanly on quota.
                     python evaluation/rag_eval.py generate --n 30 --configs hybrid-faiss,hybrid-qdrant

  3. judge       RAGAS and/or DeepEval score the stored answers
                 (faithfulness, answer relevancy, context precision/recall).
                     python evaluation/rag_eval.py judge --frameworks ragas,deepeval

  4. report      aggregates everything into
                 evaluation/results/rag_evaluation_report.{md,json} and MLflow.
                     python evaluation/rag_eval.py report

Retrieval configurations: faiss-dense, qdrant-dense, bm25, hybrid-faiss,
hybrid-qdrant.  The Qdrant configurations never silently fall back to FAISS
during evaluation (that would make the comparison meaningless).

Honest-measurement notes (also written into the report):
  * LLM-judged metrics use Gemini as judge; set GEMINI_JUDGE_MODEL to use a
    model different from the generator.
  * context precision/recall use the gold paper's abstract as the reference.
  * the 141 queries were written for the first 10,000 papers; with 35,000
    papers in the index they act as a harder retrieval test but they do not
    cover the 25,000 newer papers.
"""

import argparse
import json
import math
import os
import random
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, ".."))
RESULTS = os.path.join(HERE, "results")

sys.path.insert(0, ROOT)
sys.path.insert(0, HERE)

import rag_metrics as rmx
import retrieval_metrics as rm

RETRIEVAL_FILE = os.path.join(RESULTS, "rag_retrieval.json")
GENERATIONS_FILE = os.path.join(RESULTS, "rag_generations.jsonl")
JUDGMENTS_FILE = os.path.join(RESULTS, "rag_judgments.jsonl")
REPORT_JSON = os.path.join(RESULTS, "rag_evaluation_report.json")
REPORT_MD = os.path.join(RESULTS, "rag_evaluation_report.md")

KS = (1, 3, 5, 10)

CONFIGS = {
    "faiss-dense": {"mode": "dense", "backend": "faiss"},
    "qdrant-dense": {"mode": "dense", "backend": "qdrant"},
    "bm25": {"mode": "bm25", "backend": None},
    "hybrid-faiss": {"mode": "hybrid", "backend": "faiss"},
    "hybrid-qdrant": {"mode": "hybrid", "backend": "qdrant"},
}


# --------------------------------------------------
# JSONL cache helpers (pure)
# --------------------------------------------------

def read_jsonl(path):
    if not os.path.exists(path):
        return []

    rows = []

    with open(path, encoding="utf-8") as handle:
        for line in handle:
            line = line.strip()

            if line:
                try:
                    rows.append(json.loads(line))
                except ValueError:
                    continue            # a half-written last line after a crash

    return rows


def append_jsonl(path, row):
    os.makedirs(os.path.dirname(path), exist_ok=True)

    with open(path, "a", encoding="utf-8") as handle:
        handle.write(json.dumps(row, ensure_ascii=False) + "\n")


def sample_queries(rows, n, seed=42, styles=None):
    """Deterministic sample (same seed -> same queries -> comparable runs)."""

    pool = [r for r in rows if not styles or r.get("style", "legacy") in styles]
    pool = sorted(pool, key=lambda r: (r["paper_id"], r["query"]))
    random.Random(seed).shuffle(pool)

    return pool[:n] if n else pool


def query_id(row):
    return f"{row['paper_id']}|{row['query'][:60]}"


# --------------------------------------------------
# Stage 1: retrieval
# --------------------------------------------------

def retrieve_ids(config, question, k):
    """Paper ids for one retrieval configuration (production code paths)."""

    from services import rag_service as rag

    spec = CONFIGS[config]

    if spec["mode"] == "bm25":
        return rag.bm25_retrieve(question, top_k=k)

    if spec["mode"] == "dense":
        return rag.dense_retrieve(
            question, top_k=k, backend=spec["backend"],
            min_similarity=0.0, allow_fallback=False,
        )

    return [
        p.id for p in rag.hybrid_retrieve(
            question, top_k=k, backend=spec["backend"],
            min_similarity=0.0, allow_fallback=False,
        )
    ]


def evaluate_retrieval(config, rows, retrieve=retrieve_ids, depth=10):
    gold = [r["paper_id"] for r in rows]
    rankings, latencies = [], []

    for row in rows:
        started = time.perf_counter()
        rankings.append(list(retrieve(config, row["query"], depth)))
        latencies.append((time.perf_counter() - started) * 1000)

    by_style = {}

    for style in sorted({r.get("style", "legacy") for r in rows}):
        idx = [i for i, r in enumerate(rows) if r.get("style", "legacy") == style]
        by_style[style] = {
            "n": len(idx),
            **rm.score_rankings([rankings[i] for i in idx], [gold[i] for i in idx], KS),
        }

    return {
        "config": config,
        **CONFIGS[config],
        "n_queries": len(rows),
        "metrics": rm.score_rankings(rankings, gold, KS),
        "latency_ms": rm.latency_summary(latencies),
        "by_style": by_style,
    }


def cmd_retrieval(args):
    from app import app
    from services import experiment_tracking as et
    from services import semantic_search as ss

    rows = json.load(open(args.eval_set, encoding="utf-8"))

    for row in rows:
        row.setdefault("style", "legacy")

    rows = rows[:args.limit] if args.limit else rows

    results = []

    with app.app_context():
        from models.paper import Paper

        corpus = Paper.query.count()

        for name in [c.strip() for c in args.configs.split(",") if c.strip()]:
            print(f"== {name}")

            try:
                result = evaluate_retrieval(name, rows)
            except RuntimeError as exc:
                print(f"   skipped: {exc}")
                continue

            result["corpus_size"] = corpus
            results.append(result)
            print("  ", json.dumps(result["metrics"]), "p50 ms:", result["latency_ms"].get("p50"))

            with et.start_run("rag-retrieval-configs", name, enabled=not args.no_mlflow) as run:
                run.params({
                    "config": name, "mode": result["mode"], "backend": result["backend"],
                    "embedding_model": ss.EMBED_MODEL, "n_queries": len(rows),
                    "corpus_size": corpus, "eval_set_sha256": et.file_sha256(args.eval_set),
                })
                run.metrics({**result["metrics"],
                             **{f"latency_ms.{k}": v for k, v in result["latency_ms"].items()}})
                run.dict(result, "retrieval_result.json")

    os.makedirs(RESULTS, exist_ok=True)

    with open(RETRIEVAL_FILE, "w", encoding="utf-8") as handle:
        json.dump({"configs": results, "generated_at": time.strftime("%Y-%m-%d %H:%M:%S")}, handle, indent=2)

    print(f"saved {RETRIEVAL_FILE}")


# --------------------------------------------------
# Stage 2: generate
# --------------------------------------------------

def cmd_generate(args):
    from app import app
    from models.paper import Paper
    from services import rag_service as rag
    from services.llm import QUOTA_EXCEEDED

    rows = json.load(open(args.eval_set, encoding="utf-8"))
    styles = {s.strip() for s in args.styles.split(",") if s.strip()} or None
    chosen = sample_queries(rows, args.n, args.seed, styles)

    done = {(g["config"], g["id"]) for g in read_jsonl(GENERATIONS_FILE)}
    configs = [c.strip() for c in args.configs.split(",") if c.strip()]

    print(f"{len(chosen)} queries x {len(configs)} configs; {len(done)} already cached")

    for config in configs:
        spec = CONFIGS[config]

        for row in chosen:
            qid = query_id(row)

            if (config, qid) in done:
                continue

            with app.app_context():
                try:
                    result = rag.answer_question_detailed(
                        row["query"], retrieval_mode=spec["mode"], backend=spec["backend"],
                        use_fulltext=args.fulltext, allow_fallback=False,
                    )
                except RuntimeError as exc:
                    print(f"{config}: skipped ({exc})")
                    break

                if result.answer == QUOTA_EXCEEDED:
                    print("Gemini quota reached - progress is saved. Run the same command again later.")
                    return

                gold = Paper.query.get(row["paper_id"])

                record = {
                    "config": config, "id": qid, "question": row["query"],
                    "style": row.get("style", "legacy"), "gold_id": row["paper_id"],
                    "reference": " ".join((gold.abstract if gold else "").split()),
                    "answer": result.answer, "is_real_answer": result.is_real_answer,
                    "source_ids": [p.id for p in result.papers],
                    "gold_in_sources": row["paper_id"] in [p.id for p in result.papers],
                    "contexts": result.contexts, "used_fulltext": result.used_fulltext,
                    "timings_ms": {k: round(v, 1) for k, v in result.timings_ms.items()},
                }

            append_jsonl(GENERATIONS_FILE, record)
            done.add((config, qid))
            print(f"[{config}] {len(done)} done  gold_in_sources={record['gold_in_sources']}  "
                  f"{result.answer[:60]!r}")
            time.sleep(args.sleep)

    print("generation finished")


# --------------------------------------------------
# Stage 3: judge
# --------------------------------------------------

def cmd_judge(args):
    import judges

    frameworks = [f.strip() for f in args.frameworks.split(",") if f.strip()]
    generations = [g for g in read_jsonl(GENERATIONS_FILE) if g.get("is_real_answer") and g["contexts"]]
    done = {(j["framework"], j["config"], j["id"]) for j in read_jsonl(JUDGMENTS_FILE)}

    if args.limit:
        generations = generations[:args.limit]

    if not generations:
        print("Nothing to judge: run the 'generate' stage first.")
        return

    judge = judges.JudgeLLM(min_interval=args.interval)
    print(f"judge model: {judge.name}; {len(generations)} answers; frameworks: {frameworks}")

    scorers = {}

    if "ragas" in frameworks:
        scorers["ragas"] = rmx.RagasScorer(
            judges.make_ragas_llm(judge),
            judges.make_ragas_embeddings(judges.bge_encoder()),
        )

    if "deepeval" in frameworks:
        scorers["deepeval"] = rmx.DeepEvalScorer(judges.make_deepeval_llm(judge))

    for framework, scorer in scorers.items():
        for gen in generations:
            key = (framework, gen["config"], gen["id"])

            if key in done:
                continue

            sample = {k: gen[k] for k in ("question", "answer", "contexts", "reference")}
            sample["id"] = gen["id"]

            errors = {}

            try:
                out = scorer.score(sample)
                scores, errors = out if isinstance(out, tuple) else (out, {})
            except judges.JudgeQuotaExceeded:
                scores = None
            except Exception as exc:
                scores = {m: rmx.NAN for m in rmx.METRICS}
                errors = {"all": f"{type(exc).__name__}: {str(exc)[:150]}"}

            if judge.quota_hit:
                print("Judge quota reached - progress is saved. Run the same command again later.")
                return

            row = {"framework": framework, "config": gen["config"], "id": gen["id"],
                   "judge_model": judge.name, "scores": scores, "errors": errors}
            append_jsonl(JUDGMENTS_FILE, row)
            done.add(key)
            shown = {k: (None if rmx.is_nan(v) else round(v, 3)) for k, v in scores.items()}
            print(f"[{framework}/{gen['config']}] {shown}")

    print("judging finished")


# --------------------------------------------------
# Stage 4: report
# --------------------------------------------------

def build_report(retrieval, generations, judgments):
    """Pure aggregation: no I/O, easy to test."""

    report = {"retrieval": {}, "generation": {}, "judged": {}}

    for result in (retrieval or {}).get("configs", []):
        report["retrieval"][result["config"]] = {
            "n_queries": result["n_queries"], "corpus_size": result.get("corpus_size"),
            **result["metrics"], "latency_ms": result["latency_ms"],
        }

    for config in sorted({g["config"] for g in generations}):
        rows = [g for g in generations if g["config"] == config]
        real = [g for g in rows if g.get("is_real_answer")]

        def avg(key):
            vals = [g["timings_ms"][key] for g in rows if key in g.get("timings_ms", {})]
            return round(sum(vals) / len(vals), 1) if vals else None

        report["generation"][config] = {
            "n": len(rows),
            "real_answers": len(real),
            "refusals_or_failures": len(rows) - len(real),
            "gold_paper_in_sources": round(sum(1 for g in rows if g.get("gold_in_sources")) / len(rows), 3),
            "avg_retrieval_ms": avg("retrieval"), "avg_llm_ms": avg("llm"), "avg_total_ms": avg("total"),
        }

    for framework in sorted({j["framework"] for j in judgments}):
        for config in sorted({j["config"] for j in judgments if j["framework"] == framework}):
            rows = [j["scores"] for j in judgments
                    if j["framework"] == framework and j["config"] == config and j.get("scores")]
            report["judged"].setdefault(framework, {})[config] = {
                "n": len(rows), "metrics": rmx.aggregate(rows),
            }

    return report


def _fmt(value, digits=3):
    return "n/a" if value is None or (isinstance(value, float) and math.isnan(value)) else f"{value:.{digits}f}"


def render_markdown(report, meta):
    lines = ["# RAG evaluation report", "",
             f"_Generated {meta['generated_at']} from files in `evaluation/results/`. "
             "Every number below was computed by this harness; nothing is hand-written._", ""]

    if report["retrieval"]:
        lines += ["## Retrieval (all queries, no LLM)", "",
                  "| Configuration | n | Recall@1 | Recall@5 | Recall@10 | MRR@10 | NDCG@10 | p50 ms | p95 ms |",
                  "|---|---|---|---|---|---|---|---|---|"]

        for name, r in report["retrieval"].items():
            lines.append(
                f"| {name} | {r['n_queries']} | {_fmt(r.get('Recall@1'))} | {_fmt(r.get('Recall@5'))} | "
                f"{_fmt(r.get('Recall@10'))} | {_fmt(r.get('MRR@10'))} | {_fmt(r.get('NDCG@10'))} | "
                f"{_fmt(r['latency_ms'].get('p50'), 1)} | {_fmt(r['latency_ms'].get('p95'), 1)} |")

        corpus = next(iter(report["retrieval"].values())).get("corpus_size")
        lines += ["", f"Corpus size during this run: {corpus}.", ""]
    else:
        lines += ["## Retrieval", "", "_Not run yet:_ `python evaluation/rag_eval.py retrieval`", ""]

    if report["generation"]:
        lines += ["## Generation (sampled queries, real pipeline)", "",
                  "| Configuration | n | real answers | refusals/failures | gold paper in sources | avg retrieval ms | avg LLM ms |",
                  "|---|---|---|---|---|---|---|"]

        for name, g in report["generation"].items():
            lines.append(f"| {name} | {g['n']} | {g['real_answers']} | {g['refusals_or_failures']} | "
                         f"{_fmt(g['gold_paper_in_sources'])} | {_fmt(g['avg_retrieval_ms'], 0)} | {_fmt(g['avg_llm_ms'], 0)} |")

        lines.append("")
    else:
        lines += ["## Generation", "", "_Not run yet:_ `python evaluation/rag_eval.py generate`", ""]

    if report["judged"]:
        for framework, configs in report["judged"].items():
            lines += [f"## {framework.upper()} (LLM-judged)", "",
                      "| Configuration | n | faithfulness | answer relevancy | context precision | context recall |",
                      "|---|---|---|---|---|---|"]

            for name, entry in configs.items():
                m = entry["metrics"]
                cells = " | ".join(
                    f"{_fmt(m[k]['mean'])} ({m[k]['n_valid']})" for k in rmx.METRICS
                )
                lines.append(f"| {name} | {entry['n']} | {cells} |")

            lines += ["", "_Cell format: mean (number of samples where the metric could be computed)._", ""]
    else:
        lines += ["## RAGAS / DeepEval", "", "_Not run yet:_ `python evaluation/rag_eval.py judge`", ""]

    lines += [
        "## How to read these numbers", "",
        "- Retrieval metrics are exact: each query has one gold paper (`eval_set.json`).",
        "- Faithfulness / answer relevancy / context precision / context recall are scored by an LLM judge "
        f"(`{meta.get('judge_model') or 'not run'}`). Judges are noisy and biased towards their own style; "
        "treat differences of a few points between configurations as noise.",
        "- Context precision/recall use the gold paper's abstract as the reference answer, which is a proxy, "
        "not a human-written reference.",
        "- The queries were written for the original 10,000 papers; they do not test the 25,000 newer papers.",
        "- Sample sizes are small (set by `--n`); the cell counts above show how many samples were valid.",
    ]

    return "\n".join(lines) + "\n"


def cmd_report(args):
    from services import experiment_tracking as et

    retrieval = json.load(open(RETRIEVAL_FILE, encoding="utf-8")) if os.path.exists(RETRIEVAL_FILE) else None
    generations = read_jsonl(GENERATIONS_FILE)
    judgments = read_jsonl(JUDGMENTS_FILE)

    report = build_report(retrieval, generations, judgments)
    judge_models = sorted({j.get("judge_model") for j in judgments if j.get("judge_model")})
    meta = {"generated_at": time.strftime("%Y-%m-%d %H:%M:%S"), "judge_model": ", ".join(judge_models)}

    os.makedirs(RESULTS, exist_ok=True)

    with open(REPORT_JSON, "w", encoding="utf-8") as handle:
        json.dump({"meta": meta, **report}, handle, indent=2)

    markdown = render_markdown(report, meta)

    with open(REPORT_MD, "w", encoding="utf-8") as handle:
        handle.write(markdown)

    print(markdown)
    print(f"saved {REPORT_MD}")

    if args.no_mlflow:
        return

    configs = set(report["retrieval"]) | set(report["generation"])

    for framework, entries in report["judged"].items():
        configs |= set(entries)

    for config in sorted(configs):
        metrics = {}
        metrics.update({k: v for k, v in report["retrieval"].get(config, {}).items()
                        if isinstance(v, (int, float))})
        metrics.update({f"gen.{k}": v for k, v in report["generation"].get(config, {}).items()
                        if isinstance(v, (int, float))})

        for framework, entries in report["judged"].items():
            for metric, stats in entries.get(config, {}).get("metrics", {}).items():
                metrics[f"{framework}.{metric}"] = stats["mean"]

        with et.start_run("rag-evaluation", config, tags={"stage": "report"}) as run:
            run.params({"config": config, "judge_model": meta["judge_model"]})
            run.metrics(metrics)
            run.text(markdown, "rag_evaluation_report.md")


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("stage", choices=["retrieval", "generate", "judge", "report"])
    parser.add_argument("--eval-set", default=os.path.join(HERE, "eval_set.json"))
    parser.add_argument("--configs", default=None)
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--n", type=int, default=30, help="generate: number of sampled queries")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--styles", default="paraphrase", help="generate: query styles to sample")
    parser.add_argument("--fulltext", action="store_true",
                        help="generate: use PDF full-text passages (slow, downloads PDFs)")
    parser.add_argument("--sleep", type=float, default=4.0, help="generate: seconds between LLM calls")
    parser.add_argument("--frameworks", default="ragas,deepeval")
    parser.add_argument("--interval", type=float, default=None, help="judge: min seconds between judge calls")
    parser.add_argument("--no-mlflow", action="store_true")
    args = parser.parse_args()

    if args.configs is None:
        args.configs = ",".join(CONFIGS) if args.stage == "retrieval" else "hybrid-faiss,hybrid-qdrant"

    {"retrieval": cmd_retrieval, "generate": cmd_generate, "judge": cmd_judge, "report": cmd_report}[args.stage](args)


if __name__ == "__main__":
    main()
