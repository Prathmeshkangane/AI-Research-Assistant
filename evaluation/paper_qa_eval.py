"""
Score real "Ask About This Paper" answers with DeepEval, log the result to MLflow.

Every answered question is stored in MySQL (table paper_qa) together with the
exact texts the model saw (column ``contexts``), so quality can be measured
afterwards without re-running anything:

    python evaluation/paper_qa_eval.py --n 20
    python evaluation/paper_qa_eval.py --n 20 --with-reference      # adds precision / recall

Metrics (DeepEval, Gemini as judge - set GEMINI_JUDGE_MODEL to use a model other than the generator):
  faithfulness         is the answer supported by the contexts?
  answer_relevancy     does the answer address the question?
  contextual_relevancy are the retrieved contexts relevant to the question?
  contextual_precision / contextual_recall   only with --with-reference, using the paper's abstract as
                       the reference answer (a proxy, not a human-written reference)

Abstained / error rows are counted but not scored.  A metric that cannot be computed is NaN, never 0.
Results: evaluation/results/paper_qa_quality.json and MLflow experiment ``paper-qa-quality``.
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
sys.path.insert(0, ROOT)
sys.path.insert(0, HERE)

os.environ.setdefault("DEEPEVAL_TELEMETRY_OPT_OUT", "YES")

NAN = float("nan")


def build_metrics(model, with_reference):
    from deepeval.metrics import (
        AnswerRelevancyMetric,
        ContextualPrecisionMetric,
        ContextualRecallMetric,
        ContextualRelevancyMetric,
        FaithfulnessMetric,
    )

    classes = {
        "faithfulness": FaithfulnessMetric,
        "answer_relevancy": AnswerRelevancyMetric,
        "contextual_relevancy": ContextualRelevancyMetric,
    }

    if with_reference:
        classes["contextual_precision"] = ContextualPrecisionMetric
        classes["contextual_recall"] = ContextualRecallMetric

    return classes


def score_row(row, model, with_reference=False):
    """
    ``row`` = {"question", "answer", "contexts": [str], "reference": str | None}
    Returns ({metric: float|nan}, {metric: error text}).
    """

    from deepeval.test_case import LLMTestCase

    case = LLMTestCase(
        input=row["question"],
        actual_output=row["answer"],
        expected_output=row.get("reference") or None,
        retrieval_context=list(row["contexts"]),
    )

    scores, errors = {}, {}

    for name, cls in build_metrics(model, with_reference).items():
        metric = cls(threshold=0.5, model=model, include_reason=False, async_mode=False, verbose_mode=False)

        try:
            metric.measure(case, _show_indicator=False)
            scores[name] = float(metric.score) if metric.score is not None else NAN
        except Exception as exc:
            scores[name] = NAN
            errors[name] = f"{type(exc).__name__}: {str(exc)[:140]}"

    return scores, errors


def summarize(all_scores):
    out = {}

    for name in sorted({k for s in all_scores for k in s}):
        values = [s[name] for s in all_scores if name in s and not math.isnan(s[name])]
        out[name] = {"mean": (sum(values) / len(values)) if values else NAN,
                     "n_valid": len(values), "n_nan": len(all_scores) - len(values)}

    return out


def load_rows(limit, seed, with_reference):
    """Answered rows from MySQL -> scoring rows, plus counts by status."""

    from app import app
    from models.paper import Paper
    from models.paper_qa import PaperQA

    with app.app_context():
        counts = {}

        for status, in PaperQA.query.with_entities(PaperQA.status).all():
            counts[status] = counts.get(status, 0) + 1

        answered = PaperQA.query.filter_by(status="answered").all()
        random.Random(seed).shuffle(answered)
        rows = []

        for r in answered:
            try:
                contexts = json.loads(r.contexts or "[]")
            except ValueError:
                contexts = []

            if not contexts:
                continue

            paper = Paper.query.get(r.paper_id)
            rows.append({"id": r.id, "question": r.question, "answer": r.answer, "contexts": contexts,
                         "reference": " ".join((paper.abstract or "").split()) if (paper and with_reference) else None})

            if len(rows) >= limit:
                break

    return rows, counts


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--n", type=int, default=20)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--with-reference", action="store_true")
    parser.add_argument("--interval", type=float, default=None, help="seconds between judge calls")
    parser.add_argument("--no-mlflow", action="store_true")
    args = parser.parse_args()

    import judges
    from services import experiment_tracking as et

    rows, counts = load_rows(args.n, args.seed, args.with_reference)

    if not rows:
        print(f"No answered questions with stored contexts yet (status counts: {counts}). "
              "Ask a few questions in the app first.")
        return

    judge = judges.JudgeLLM(min_interval=args.interval)
    model = judges.make_deepeval_llm(judge)
    print(f"scoring {len(rows)} answers with judge {judge.name}")

    scored, errors = [], []

    for row in rows:
        scores, errs = score_row(row, model, args.with_reference)

        if judge.quota_hit:
            print("Judge quota reached; reporting what was scored so far.")
            break

        scored.append(scores)
        errors.append(errs)
        print({k: (None if math.isnan(v) else round(v, 3)) for k, v in scores.items()})

    summary = summarize(scored)
    report = {"generated_at": time.strftime("%Y-%m-%d %H:%M:%S"), "judge_model": judge.name,
              "status_counts": counts, "n_scored": len(scored), "with_reference": args.with_reference,
              "summary": summary}

    os.makedirs(os.path.join(HERE, "results"), exist_ok=True)

    with open(os.path.join(HERE, "results", "paper_qa_quality.json"), "w", encoding="utf-8") as handle:
        json.dump(report, handle, indent=2)

    print(json.dumps(report, indent=2))

    if not args.no_mlflow:
        with et.start_run("paper-qa-quality", "deepeval", tags={"stage": "online-sample"}) as run:
            run.params({"judge_model": judge.name, "n_scored": len(scored), "with_reference": args.with_reference})
            run.metrics({**{f"{k}": v["mean"] for k, v in summary.items()},
                         **{f"status.{k}": v for k, v in counts.items()}})
            run.dict(report, "paper_qa_quality.json")


if __name__ == "__main__":
    main()
