"""
Structured output for per-paper Q&A: schema validation and grounding checks.

The model must return JSON:

    {"answer": "... [S1] ...", "supported": true,
     "citations": [{"source": "S1", "quote": "words copied from S1"}]}

``parse_answer``      JSON -> validated ``PaperAnswer`` (pydantic) or ``SchemaError``
``check_grounding``   proves the answer is backed by the sources we gave the model:
    1. every cited source id exists,
    2. every quote really occurs in the cited source (whitespace/hyphenation tolerant),
    3. every [Sn] marker in the answer refers to a real source,
    4. every number in the answer occurs in the sources,
    5. enough of the answer's content words occur in the cited sources.
If any of this fails the caller abstains instead of showing the answer.
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass, field
from typing import Dict, List, Optional

from pydantic import BaseModel, Field, ValidationError, field_validator

MAX_ANSWER_CHARS = 4000
MAX_QUOTE_CHARS = 400
MIN_QUOTE_COVERAGE = 0.85
MIN_ANSWER_GROUNDING = 0.5


class SchemaError(Exception):
    """The model output is not valid JSON or does not match the schema."""


class Citation(BaseModel):
    source: str
    quote: str = ""

    @field_validator("source")
    @classmethod
    def _source_id(cls, value):
        value = (value or "").strip().upper()

        if not re.fullmatch(r"S\d{1,2}", value):
            raise ValueError("source must look like S1")

        return value

    @field_validator("quote")
    @classmethod
    def _trim_quote(cls, value):
        return (value or "").strip()[:MAX_QUOTE_CHARS]


class PaperAnswer(BaseModel):
    answer: str = ""
    supported: bool
    citations: List[Citation] = Field(default_factory=list, max_length=12)

    @field_validator("answer")
    @classmethod
    def _trim_answer(cls, value):
        return (value or "").strip()[:MAX_ANSWER_CHARS]


_FENCE = re.compile(r"^\s*```(?:json)?\s*|\s*```\s*$", re.IGNORECASE)


def parse_answer(raw: str) -> PaperAnswer:
    text = _FENCE.sub("", (raw or "").strip()).strip()
    data = None

    try:
        data = json.loads(text)
    except ValueError:
        start, end = text.find("{"), text.rfind("}")

        if 0 <= start < end:
            try:
                data = json.loads(text[start:end + 1])
            except ValueError:
                data = None

    if not isinstance(data, dict):
        raise SchemaError("output was not a JSON object")

    try:
        return PaperAnswer.model_validate(data)
    except ValidationError as exc:
        raise SchemaError(f"output did not match the schema: {exc.errors()[0]['msg']}") from exc


# --------------------------------------------------
# Grounding
# --------------------------------------------------

def _norm(text: str) -> str:
    text = (text or "").lower()
    text = text.replace("-\n", "").replace("\u00ad", "")          # PDF hyphenation
    text = re.sub(r"[^a-z0-9%.\s]", " ", text)
    return " ".join(text.split())


def _tokens(text: str) -> List[str]:
    return _norm(text).split()


def quote_in_source(quote: str, source_text: str) -> bool:
    q, s = _norm(quote), _norm(source_text)

    if not q:
        return False

    if q in s:
        return True

    q_tokens = q.split()

    if len(q_tokens) < 4:
        return False

    s_tokens = set(s.split())

    return sum(t in s_tokens for t in q_tokens) / len(q_tokens) >= MIN_QUOTE_COVERAGE


_STOP = set(
    "the a an of and or to in on for with by is are was were be been this that these those it its as at from "
    "which we our their they them can may also not no yes than then into over under between using used use based "
    "paper authors author results result show shows shown study studies work method methods approach".split()
)

_NUMBER = re.compile(r"(?<![A-Za-z\[])\d+(?:[.,]\d+)?%?")
_MARKER = re.compile(r"\[(S\d{1,2}(?:\s*,\s*S\d{1,2})*)\]", re.IGNORECASE)


@dataclass
class Grounding:
    ok: bool
    problems: List[str] = field(default_factory=list)
    verified_citations: List[Citation] = field(default_factory=list)
    coverage: float = 0.0


def check_grounding(answer: PaperAnswer, sources: Dict[str, str]) -> Grounding:
    """``sources`` maps ``S1`` -> the exact text shown to the model."""

    problems: List[str] = []
    verified: List[Citation] = []

    for cite in answer.citations:
        text = sources.get(cite.source)

        if text is None:
            problems.append(f"cites unknown source {cite.source}")
        elif not quote_in_source(cite.quote, text):
            problems.append(f"quote not found in {cite.source}")
        else:
            verified.append(cite)

    for group in _MARKER.findall(answer.answer):
        for sid in re.findall(r"S\d{1,2}", group.upper()):
            if sid not in sources:
                problems.append(f"answer cites unknown source {sid}")

    if not verified:
        problems.append("no citation could be verified")

    cited_text = " ".join(sources[c.source] for c in verified) or ""
    body = _MARKER.sub(" ", answer.answer)

    cited_norm = _norm(" ".join(sources.values()))

    for number in _NUMBER.findall(body):
        plain = number.replace(",", "")

        if plain not in cited_norm.replace(",", ""):
            problems.append(f"number {number} does not appear in the sources")

    words = [w for w in _tokens(body) if len(w) > 3 and w not in _STOP and not w.isdigit()]
    coverage = 1.0

    if words:
        pool = set(_tokens(cited_text))
        coverage = sum(w in pool for w in words) / len(words)

        if coverage < MIN_ANSWER_GROUNDING:
            problems.append(f"only {coverage:.0%} of the answer's content words appear in the cited sources")

    return Grounding(ok=not problems, problems=problems, verified_citations=verified, coverage=round(coverage, 3))
