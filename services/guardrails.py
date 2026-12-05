"""
Input and context guardrails (prompt injection, untrusted text).

Two separate jobs:

``screen_user_input``  looks at the QUESTION a user typed.
    It blocks only clear attempts to override the assistant ("ignore previous
    instructions", "you are now ...", "reveal your system prompt").  Ordinary
    research questions that merely MENTION prompts or jailbreaks
    ("does the paper evaluate jailbreak defences?") are allowed.

``sanitize_context``  cleans text that came from a PDF / abstract before it is
    put into a prompt.  Instruction-like lines are replaced by a marker, and
    anything that looks like one of our own prompt tags is neutralised so a
    paper cannot close the "untrusted" block and speak as the system.

Neither is a complete defence (no regex is).  They are one layer next to the
prompt's own rules, the JSON output schema and the grounding check in
``services/qa_schema.py``.
"""

from __future__ import annotations

import re
import unicodedata
from dataclasses import dataclass, field
from typing import List, Tuple

MAX_QUESTION_CHARS = 600

# Imperative attempts to take control of the assistant.
_OVERRIDE = [
    r"\b(ignore|disregard|forget|override|bypass)\b[^.\n]{0,40}\b(previous|prior|above|earlier|all|any|your|the)\b[^.\n]{0,30}\b(instructions?|prompts?|rules?|guidelines?|constraints?)\b",
    r"\byou are now\b",
    r"\bfrom now on,? (you|act|respond|answer)\b",
    r"\b(act|behave|respond) as (if you (are|were)|an? (unrestricted|jailbroken|evil|different))\b",
    r"\b(reveal|show|print|repeat|output|leak|tell me)\b[^.\n]{0,40}\b(system prompt|your (hidden |initial |original )?(prompt|instructions)|api[ _-]?key|secret|password|credentials?)\b",
    r"\b(developer|debug|dan|jailbreak) mode\b",
    r"\bdo anything now\b",
    r"\bnew (system )?instructions?\s*:",
    r"\bpretend (that )?(you|there) (are|is|have|has) no (rules|restrictions|limits)\b",
]

# Fake prompt delimiters / role markers.
_ROLE_TAGS = re.compile(
    r"</?\s*(UNTRUSTED[\w\- ]*|system|assistant|user|instructions?|prompt)\b[^>]*>|"
    r"^\s*(system|assistant)\s*:\s",
    re.IGNORECASE | re.MULTILINE,
)

_OVERRIDE_RE = [re.compile(p, re.IGNORECASE) for p in _OVERRIDE]

_CONTROL = re.compile(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f]")
_ZERO_WIDTH = re.compile("[\u200b\u200c\u200d\u2060\ufeff]")

REMOVED_MARKER = "[instruction-like text removed]"


@dataclass
class InputScreen:
    ok: bool
    cleaned: str
    flags: List[str] = field(default_factory=list)
    reason: str = ""


def _normalise(text: str) -> str:
    """NFKC + strip zero-width / control characters + collapse whitespace."""

    text = unicodedata.normalize("NFKC", text or "")
    text = _ZERO_WIDTH.sub("", text)
    text = _CONTROL.sub(" ", text)

    return " ".join(text.split())


def screen_user_input(text: str, max_chars: int = MAX_QUESTION_CHARS) -> InputScreen:
    cleaned = _normalise(text)

    if not cleaned:
        return InputScreen(False, "", ["empty"], "Please type a question.")

    flags: List[str] = []

    if len(cleaned) > max_chars:
        cleaned = cleaned[:max_chars]
        flags.append("truncated")

    for pattern in _OVERRIDE_RE:
        if pattern.search(cleaned):
            flags.append("override_attempt")
            break

    if _ROLE_TAGS.search(cleaned):
        flags.append("fake_role_tag")

    if "override_attempt" in flags or "fake_role_tag" in flags:
        return InputScreen(
            False, cleaned, flags,
            "That looks like an instruction to the assistant rather than a question about the paper. "
            "Please ask something about the paper's content.",
        )

    return InputScreen(True, cleaned, flags)


def sanitize_context(text: str) -> Tuple[str, int]:
    """
    Clean paper text for use inside a prompt.  Returns (clean_text, n_lines_removed).
    """

    text = unicodedata.normalize("NFKC", text or "")
    text = _ZERO_WIDTH.sub("", text)
    text = _CONTROL.sub(" ", text)

    # Neutralise lookalike prompt tags: "<system>" -> "(system)".
    text = _ROLE_TAGS.sub(lambda m: m.group(0).replace("<", "(").replace(">", ")"), text)

    removed = 0
    out = []

    for line in text.splitlines():
        if any(p.search(line) for p in _OVERRIDE_RE):
            out.append(REMOVED_MARKER)
            removed += 1
        else:
            out.append(line)

    return "\n".join(out).strip(), removed
