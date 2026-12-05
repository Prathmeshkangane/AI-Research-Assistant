"""
Gemini "judge" adapters for RAGAS and DeepEval.

Both frameworks need an LLM that grades answers.  This module wraps ONE
callable (``prompt -> text``) three ways:

  RagasJudge       LangChain LLM  -> ragas.llms.LangchainLLMWrapper
  DeepEvalJudge    DeepEvalBaseLLM
  BgeEmbeddings    LangChain Embeddings backed by the project's BGE model
                   (RAGAS answer-relevancy compares embeddings)

Design points
-------------
* Throttled: ``JUDGE_MIN_INTERVAL_SECONDS`` (default 4s) between calls, shared
  by every thread, so the Gemini free tier is not hammered.
* Failure-aware: ``services.llm.generate_text`` returns an apology string on
  failure; a judge must never grade that text, so it raises instead.
  Quota exhaustion raises ``JudgeQuotaExceeded`` and is remembered
  (``judge.quota_hit``) so the runner can stop and save progress.
* The judge model is set with ``GEMINI_JUDGE_MODEL`` (default: the app's
  ``GEMINI_MODEL``).  Using the generator model as its own judge is biased;
  set a different model if you have access to one.
"""

from __future__ import annotations

import json
import logging
import os
import re
import threading
import time
from typing import Any, Callable, List, Optional

log = logging.getLogger(__name__)


class JudgeError(Exception):
    """The judge could not produce a usable answer."""


class JudgeQuotaExceeded(JudgeError):
    """Daily / per-minute quota is exhausted; stop and resume later."""


_FENCE = re.compile(r"^\s*```(?:json)?\s*|\s*```\s*$", re.IGNORECASE)


def strip_fences(text):
    """Remove a surrounding ```json ... ``` fence (Gemini often adds one)."""

    return _FENCE.sub("", (text or "").strip()).strip()


def parse_json_loose(text):
    """JSON from model output; tolerates fences and leading/trailing prose."""

    text = strip_fences(text)

    try:
        return json.loads(text)
    except ValueError:
        pass

    for opener, closer in (("{", "}"), ("[", "]")):
        start, end = text.find(opener), text.rfind(closer)

        if 0 <= start < end:
            try:
                return json.loads(text[start:end + 1])
            except ValueError:
                continue

    raise JudgeError(f"judge did not return JSON: {text[:120]!r}")


class JudgeLLM:
    """``prompt -> text`` with throttling and failure detection."""

    def __init__(self, call_fn: Optional[Callable[[str], str]] = None,
                 min_interval: Optional[float] = None, name: Optional[str] = None):
        self._call_fn = call_fn or self._gemini_call
        self.min_interval = (
            float(os.getenv("JUDGE_MIN_INTERVAL_SECONDS", "4"))
            if min_interval is None else min_interval
        )
        self.name = name or os.getenv("GEMINI_JUDGE_MODEL") or os.getenv("GEMINI_MODEL", "gemini-2.5-flash")
        self.calls = 0
        self.quota_hit = False
        self._lock = threading.Lock()
        self._last = 0.0
        self._model = None

    # ---- default backend: Gemini, temperature 0 ----
    def _gemini_call(self, prompt):
        import google.generativeai as genai

        from services import llm

        if self._model is None:
            genai.configure(api_key=llm.Config.GEMINI_API_KEY)
            self._model = genai.GenerativeModel(self.name)

        try:
            response = self._model.generate_content(
                prompt,
                generation_config={"temperature": 0},
                request_options={"timeout": llm.TIMEOUT_SECONDS * 2},
            )
        except Exception as exc:
            if llm.is_quota_error(exc):
                raise JudgeQuotaExceeded(str(exc)[:200]) from exc
            raise JudgeError(f"{type(exc).__name__}: {str(exc)[:200]}") from exc

        text = getattr(response, "text", None)

        if not text or not text.strip():
            raise JudgeError("empty judge response")

        return text

    def __call__(self, prompt: str) -> str:
        if self.quota_hit:
            raise JudgeQuotaExceeded("quota already exhausted in this run")

        with self._lock:
            wait = self.min_interval - (time.monotonic() - self._last)

            if wait > 0:
                time.sleep(wait)

            self._last = time.monotonic()
            self.calls += 1

        try:
            text = self._call_fn(prompt)
        except JudgeQuotaExceeded:
            self.quota_hit = True
            raise
        except JudgeError:
            raise
        except Exception as exc:
            msg = str(exc).lower()

            if "429" in msg or "quota" in msg or "resource_exhausted" in msg:
                self.quota_hit = True
                raise JudgeQuotaExceeded(str(exc)[:200]) from exc

            raise JudgeError(f"{type(exc).__name__}: {str(exc)[:200]}") from exc

        # An apology from services.llm is NOT a grade.
        try:
            from services.llm import FAILURE_MESSAGES

            if text in FAILURE_MESSAGES:
                raise JudgeError("judge returned a service-failure message")
        except ImportError:
            pass

        return text


# --------------------------------------------------
# RAGAS adapters (LangChain interfaces)
# --------------------------------------------------

def make_ragas_llm(judge: JudgeLLM):
    from langchain_core.language_models.llms import LLM
    from ragas.llms import LangchainLLMWrapper

    class _RagasJudge(LLM):
        @property
        def _llm_type(self) -> str:
            return "gemini-judge"

        def _call(self, prompt: str, stop: Optional[List[str]] = None,
                  run_manager: Any = None, **kwargs: Any) -> str:
            return strip_fences(judge(prompt))

    return LangchainLLMWrapper(_RagasJudge())


def make_ragas_embeddings(encode: Callable[[List[str]], Any]):
    """``encode(list[str]) -> array`` -> RAGAS embeddings (BGE in this project)."""

    from langchain_core.embeddings import Embeddings
    from ragas.embeddings import LangchainEmbeddingsWrapper

    class _Embeddings(Embeddings):
        def embed_documents(self, texts: List[str]) -> List[List[float]]:
            return [list(map(float, v)) for v in encode(list(texts))]

        def embed_query(self, text: str) -> List[float]:
            return self.embed_documents([text])[0]

    return LangchainEmbeddingsWrapper(_Embeddings())


def bge_encoder():
    """Encode with the model the app already loads (no second copy in memory)."""

    from services import semantic_search as ss

    def encode(texts):
        return ss.model.encode(texts, normalize_embeddings=True, convert_to_numpy=True)

    return encode


# --------------------------------------------------
# DeepEval adapter
# --------------------------------------------------

def make_deepeval_llm(judge: JudgeLLM):
    from deepeval.models import DeepEvalBaseLLM

    class _DeepEvalJudge(DeepEvalBaseLLM):
        def __init__(self):
            pass

        def load_model(self):
            return self

        def generate(self, prompt: str, schema=None):
            text = judge(prompt)

            if schema is None:
                return text

            data = parse_json_loose(text)

            try:
                return schema(**data)
            except Exception as exc:
                raise JudgeError(f"judge JSON does not match {schema.__name__}: {exc}") from exc

        async def a_generate(self, prompt: str, schema=None):
            return self.generate(prompt, schema)

        def get_model_name(self):
            return judge.name

    return _DeepEvalJudge()
