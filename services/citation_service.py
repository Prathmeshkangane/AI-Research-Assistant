"""
Citation export: BibTeX, APA-style and plain text for arXiv papers.

Pure functions (no database, no network).  Input is any object with
``id``, ``title``, ``authors``, ``categories`` and optionally ``update_date``.

Limits (also stated in the UI): arXiv metadata has no author "given/family"
split, so authors are taken as the comma/"and"-separated names arXiv lists,
and the year is the year of the FIRST arXiv version (derived from the id).
Check the result before submitting a paper.
"""

from __future__ import annotations

import re
import unicodedata

_NEW_ID = re.compile(r"^(\d{2})(\d{2})\.\d{4,5}(v\d+)?$")
_OLD_ID = re.compile(r"^[a-z\-]+(?:\.[A-Z]{2})?/(\d{2})(\d{2})\d{3}(v\d+)?$")


def arxiv_year(paper_id: str, update_date=None):
    """Year of the first arXiv version, from the id; falls back to update_date."""

    pid = (paper_id or "").strip()

    match = _NEW_ID.match(pid)

    if match:
        return 2000 + int(match.group(1))

    match = _OLD_ID.match(pid)

    if match:
        yy = int(match.group(1))
        return 1900 + yy if yy >= 91 else 2000 + yy

    text = str(update_date or "")

    return int(text[:4]) if text[:4].isdigit() else None


def parse_authors(raw: str):
    """['A. Smith', 'B. Jones'] from arXiv's author string."""

    text = " ".join((raw or "").split())
    text = re.sub(r"\([^)]*\)", "", text)                     # drop affiliations
    parts = re.split(r",|;|\sand\s|\s&\s", text)
    names = [p.strip(" .") + ("." if re.fullmatch(r"[A-Z]", p.strip(" .")) else "") for p in parts]

    return [n for n in names if n]


def _ascii(text: str) -> str:
    return unicodedata.normalize("NFKD", text).encode("ascii", "ignore").decode()


def bibtex_key(paper) -> str:
    authors = parse_authors(paper.authors)
    surname = re.sub(r"[^A-Za-z]", "", _ascii(authors[0].split()[-1])) if authors else "arxiv"
    year = arxiv_year(paper.id, getattr(paper, "update_date", None)) or ""
    first_word = next((w for w in re.findall(r"[A-Za-z]{4,}", _ascii(paper.title or ""))), "paper")

    return f"{surname.lower() or 'arxiv'}{year}{first_word.lower()}"


def _escape_outside_math(text: str) -> str:
    """Escape & % # _ outside $...$ (arXiv titles contain valid LaTeX; leave that alone)."""

    pieces = re.split(r"(\$[^$]*\$)", text)

    def esc(chunk):
        chunk = re.sub(r"(?<!\\)([&%#])", r"\\\1", chunk)
        return re.sub(r"(?<!\\)_", r"\\_", chunk)

    return "".join(p if p.startswith("$") and p.endswith("$") and len(p) > 1 else esc(p) for p in pieces)


def _balance_braces(text: str) -> str:
    depth, out = 0, []

    for ch in text:
        if ch == "{":
            depth += 1
        elif ch == "}":
            if depth == 0:
                continue
            depth -= 1

        out.append(ch)

    return "".join(out) + "}" * depth


def _clean(text: str) -> str:
    return _balance_braces(_escape_outside_math(" ".join((text or "").split())))


def to_bibtex(paper) -> str:
    authors = " and ".join(_clean(a) for a in parse_authors(paper.authors)) or "Unknown"
    year = arxiv_year(paper.id, getattr(paper, "update_date", None))
    primary = (paper.categories or "").split()[0] if (paper.categories or "").split() else ""

    fields = [
        ("title", "{" + _clean(paper.title) + "}"),
        ("author", "{" + authors + "}"),
    ]

    if year:
        fields.append(("year", "{" + str(year) + "}"))

    fields += [
        ("eprint", "{" + paper.id + "}"),
        ("archivePrefix", "{arXiv}"),
    ]

    if primary:
        fields.append(("primaryClass", "{" + primary + "}"))

    fields.append(("url", "{https://arxiv.org/abs/" + paper.id + "}"))

    body = ",\n".join(f"  {k} = {v}" for k, v in fields)

    return f"@misc{{{bibtex_key(paper)},\n{body}\n}}"


def to_apa(paper) -> str:
    names = parse_authors(paper.authors)
    year = arxiv_year(paper.id, getattr(paper, "update_date", None)) or "n.d."

    if len(names) > 6:
        who = ", ".join(names[:6]) + ", et al."
    elif len(names) > 1:
        who = ", ".join(names[:-1]) + ", & " + names[-1]
    else:
        who = names[0] if names else "Unknown"

    title = " ".join((paper.title or "").split())

    return f"{who} ({year}). {title}. arXiv preprint arXiv:{paper.id}. https://arxiv.org/abs/{paper.id}"


def to_plain(paper) -> str:
    names = parse_authors(paper.authors)
    who = ", ".join(names[:3]) + (" et al." if len(names) > 3 else "")
    year = arxiv_year(paper.id, getattr(paper, "update_date", None)) or "n.d."

    return f"{who or 'Unknown'} ({year}). \"{' '.join((paper.title or '').split())}\". arXiv:{paper.id}."


FORMATS = {"bibtex": to_bibtex, "apa": to_apa, "plain": to_plain}


def format_citation(paper, fmt: str) -> str:
    try:
        return FORMATS[fmt](paper)
    except KeyError:
        raise ValueError(f"format must be one of {sorted(FORMATS)}")
