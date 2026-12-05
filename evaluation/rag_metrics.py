"""
RAGAS and DeepEval scorers (Phase 3).

Both score ONE sample at a time so progress can be cached and a quota error
loses at most one sample.  A sample is a dict:

    {"id", "question", "answer", "contexts": [str, ...], "reference": str}

``reference`` is the gold paper's abstract (the eval set has one gold paper
per query and no hand-written reference answers).  Context precision/recall
therefore measure "do the retrieved contexts contain what the gold paper
says" - a proxy, stated as such in the report.

Canonical metric names (both frameworks): faithfulness, answer_relevancy,
context_precision, context_recall.  A metric that could not be computed is
NaN, never 0.
"""

from __future__ import annotations

import math
import os

os.environ.setdefault("DEEPEVAL_TELEMETRY_OPT_OUT", "YES")

METRICS = ("faithfulness", "answer_relevancy", "context_precision", "context_recall")

NAN = float("nan")


def is_nan(value):
    return value is None or (isinstance(value, float) and math.isnan(value))


def mean_ignore_nan(values):
    good = [v for v in values if not is_nan(v)]

    return (sum(good) / len(good)) if good else NAN


def aggregate(rows, metrics=METRICS):
    """rows = [{metric: value|nan}] -> {metric: {"mean", "n_valid", "n_nan"}}."""

    out = {}

    for name in metrics:
        values = [row.get(name, NAN) for row in rows]
        valid = [v for v in values if not is_nan(v)]

        out[name] = {
            "mean": (sum(valid) / len(valid)) if valid else NAN,
            "n_valid": len(valid),
            "n_nan": len(values) - len(valid),
        }

    return out


# --------------------------------------------------
# RAGAS
# --------------------------------------------------

class RagasScorer:
    # ragas result column -> canonical name
    COLUMNS = {
        "faithfulness": "faithfulness",
        "answer_relevancy": "answer_relevancy",
        "llm_context_precision_with_reference": "context_precision",
        "context_recall": "context_recall",
    }

    def __init__(self, llm, embeddings, timeout=180):
        from ragas.metrics import (
            Faithfulness,
            LLMContextPrecisionWithReference,
            LLMContextRecall,
            ResponseRelevancy,
        )
        from ragas.run_config import RunConfig

        self.llm = llm
        self.embeddings = embeddings
        self.run_config = RunConfig(timeout=timeout, max_workers=2, max_retries=2)
        self.metrics = [
            Faithfulness(),
            ResponseRelevancy(),
            LLMContextPrecisionWithReference(),
            LLMContextRecall(),
        ]

    def score(self, sample):
        import warnings

        from ragas import EvaluationDataset, SingleTurnSample, evaluate

        dataset = EvaluationDataset(samples=[SingleTurnSample(
            user_input=sample["question"],
            response=sample["answer"],
            retrieved_contexts=list(sample["contexts"]),
            reference=sample["reference"],
        )])

        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            result = evaluate(
                dataset,
                metrics=self.metrics,
                llm=self.llm,
                embeddings=self.embeddings,
                run_config=self.run_config,
                show_progress=False,
                raise_exceptions=False,
            )

        raw = result.scores[0] if result.scores else {}
        scores = {canonical: NAN for canonical in METRICS}

        for column, canonical in self.COLUMNS.items():
            value = raw.get(column)

            if isinstance(value, (int, float)) and not math.isnan(value):
                scores[canonical] = float(value)

        return scores


# --------------------------------------------------
# DeepEval
# --------------------------------------------------

class DeepEvalScorer:
    def __init__(self, model, threshold=0.5):
        from deepeval.metrics import (
            AnswerRelevancyMetric,
            ContextualPrecisionMetric,
            ContextualRecallMetric,
            FaithfulnessMetric,
        )

        self.model = model
        self.threshold = threshold
        self.classes = {
            "faithfulness": FaithfulnessMetric,
            "answer_relevancy": AnswerRelevancyMetric,
            "context_precision": ContextualPrecisionMetric,
            "context_recall": ContextualRecallMetric,
        }

    def score(self, sample):
        from deepeval.test_case import LLMTestCase

        case = LLMTestCase(
            input=sample["question"],
            actual_output=sample["answer"],
            expected_output=sample["reference"],
            retrieval_context=list(sample["contexts"]),
        )

        scores, errors = {}, {}

        for name, cls in self.classes.items():
            metric = cls(
                threshold=self.threshold,
                model=self.model,
                include_reason=False,
                async_mode=False,
                verbose_mode=False,
            )

            try:
                metric.measure(case, _show_indicator=False)
                value = metric.score
                scores[name] = float(value) if value is not None else NAN
            except Exception as exc:
                scores[name] = NAN
                errors[name] = f"{type(exc).__name__}: {str(exc)[:150]}"

        return scores, errors
