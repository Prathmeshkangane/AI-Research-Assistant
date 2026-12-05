"""
Section-aware, token-window chunking for full-text papers.

This is an EXPERIMENTAL pipeline used to compare chunking configurations
(for example 400/60 versus 256/40 tokens).  The production full-text path in
``fulltext_service`` (page based, 3500 characters) is unchanged.

Pipeline
--------
raw pages (text WITH line breaks)
    -> detect_sections()      heading heuristics
    -> chunk_section()        sliding window of N tokens, M tokens overlap
    -> TextChunk              text + section title + page range

Notes and limitations
---------------------
* Heading detection is heuristic (numbered headings and common section
  names).  Two-column layouts and papers without numbered headings fall back
  to a single "Body" section; chunking still works, it is just not
  section-aware for that paper.
* "Tokens" are produced by a pluggable span function.  The default is a
  cheap regex tokenizer.  It UNDERESTIMATES BERT word-piece counts, so for
  real runs pass ``hf_token_spans(model.tokenizer)`` to count with the same
  tokenizer as the embedding model (BGE has a 512 word-piece limit).
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Callable, List, Optional, Sequence, Tuple

# (start_char, end_char) of every token in a text.
Span = Tuple[int, int]
SpanFunction = Callable[[str], List[Span]]

DEFAULT_CHUNK_TOKENS = 400
DEFAULT_OVERLAP_TOKENS = 60

# Sections that carry no useful evidence for question answering.
DEFAULT_SKIP_SECTIONS = ("references", "bibliography", "acknowledgments",
                         "acknowledgements")


# --------------------------------------------------
# Configuration / results
# --------------------------------------------------

@dataclass(frozen=True)
class ChunkConfig:
    chunk_tokens: int = DEFAULT_CHUNK_TOKENS
    overlap_tokens: int = DEFAULT_OVERLAP_TOKENS

    def __post_init__(self):
        if self.chunk_tokens <= 0:
            raise ValueError("chunk_tokens must be positive")

        if not 0 <= self.overlap_tokens < self.chunk_tokens:
            raise ValueError(
                "overlap_tokens must be >= 0 and smaller than chunk_tokens"
            )

    @property
    def tag(self):
        """Short name used in collection names: ``c400_o60``."""
        return f"c{self.chunk_tokens}_o{self.overlap_tokens}"


@dataclass
class Section:
    title: str
    # [(page_number, text), ...] - text of this section on each page.
    parts: List[Tuple[int, str]] = field(default_factory=list)


@dataclass(frozen=True)
class TextChunk:
    index: int
    text: str
    section: str
    page_start: int
    page_end: int
    token_count: int


# --------------------------------------------------
# Tokenisation
# --------------------------------------------------

_REGEX_TOKEN = re.compile(r"\w+|[^\w\s]", re.UNICODE)


def regex_token_spans(text):
    """Cheap tokenizer: words and punctuation marks."""

    return [(m.start(), m.end()) for m in _REGEX_TOKEN.finditer(text)]


def hf_token_spans(tokenizer):
    """
    Build a span function from a Hugging Face *fast* tokenizer (for example
    ``SentenceTransformer(...).tokenizer``), so chunk sizes are measured in
    the embedding model's own word-pieces.
    """

    def spans(text):
        encoded = tokenizer(
            text,
            add_special_tokens=False,
            return_offsets_mapping=True,
            truncation=False,
            verbose=False,
        )
        return [
            (start, end)
            for start, end in encoded["offset_mapping"]
            if end > start
        ]

    return spans


# --------------------------------------------------
# Section detection
# --------------------------------------------------

_NUMBERED_HEADING = re.compile(
    r"^(?:\d{1,2}(?:\.\d{1,2}){0,2}\.?|[IVX]{1,5}\.)\s+"
    r"[A-Z][A-Za-z0-9 ,:;\-&()'/\u2013]{2,80}$"
)

_NAMED_HEADING = re.compile(
    r"^(?:abstract|introduction|background|related work|preliminaries|"
    r"methods?|methodology|experiments?|experimental setup|"
    r"results?|evaluation|discussion|limitations|conclusions?|"
    r"conclusions? and future work|future work|appendix|"
    r"acknowledg(?:e)?ments?|references|bibliography)$",
    re.IGNORECASE,
)


def is_heading(line):
    """True when a single line looks like a section heading."""

    text = line.strip()

    if not text or len(text) > 90:
        return False

    # Headings do not end like a sentence.
    if text.endswith((".", ",", ";")) and not re.match(r"^\d+\.?$", text):
        # "1. Introduction" ends with a letter, so this only rejects
        # sentences such as "We then show the result."
        return False

    bare = re.sub(r"^(?:\d{1,2}(?:\.\d{1,2}){0,2}\.?|[IVX]{1,5}\.)\s*", "", text)

    if _NAMED_HEADING.match(bare.strip()):
        return True

    if _NUMBERED_HEADING.match(text):
        # Reject numbered lines that are clearly list items or sentences.
        return len(text.split()) <= 10

    # ALL-CAPS short line, e.g. "INTRODUCTION"
    return text.isupper() and 3 <= len(text) <= 40 and text.isalpha()


def _clean_title(line):
    title = re.sub(
        r"^(?:\d{1,2}(?:\.\d{1,2}){0,2}\.?|[IVX]{1,5}\.)\s*",
        "",
        line.strip(),
    )
    return title.strip().title() if title.isupper() else title.strip()


def detect_sections(pages):
    """
    Split raw pages into sections.

    ``pages`` is ``[(page_number, text_with_newlines), ...]``.  Text that
    precedes the first heading is placed in a section called ``"Front matter"``
    (title, authors, abstract header) and text with no headings at all in
    ``"Body"``.
    """

    sections: List[Section] = []
    current: Optional[Section] = None
    found_heading = False

    for page_number, text in pages:

        buffer: List[str] = []

        def flush():
            if current is not None and buffer:
                joined = " ".join(" ".join(buffer).split())
                if joined:
                    current.parts.append((page_number, joined))
            buffer.clear()

        if current is None:
            current = Section(title="Front matter")
            sections.append(current)

        for line in (text or "").splitlines():

            if is_heading(line):
                flush()
                found_heading = True
                current = Section(title=_clean_title(line))
                sections.append(current)
                continue

            buffer.append(line)

        flush()

    if not found_heading:
        for section in sections:
            section.title = "Body"

    return [section for section in sections if section.parts]


def is_skipped(title, skip=DEFAULT_SKIP_SECTIONS):
    return title.strip().lower() in {s.lower() for s in skip}


# --------------------------------------------------
# Chunking
# --------------------------------------------------

def window_spans(token_count, chunk_tokens, overlap_tokens):
    """
    Token index windows ``[(start, end), ...]`` covering ``token_count``
    tokens with the requested overlap.  Because a new window only starts
    while tokens remain beyond the previous window's end, the last window
    always adds more than ``overlap_tokens`` new tokens (no tiny fragments).
    """

    if token_count <= 0:
        return []

    if token_count <= chunk_tokens:
        return [(0, token_count)]

    step = chunk_tokens - overlap_tokens
    windows = []
    start = 0

    while True:
        end = min(start + chunk_tokens, token_count)
        windows.append((start, end))

        if end >= token_count:
            break

        start += step

    return windows


def chunk_section(
    section,
    config,
    first_index=0,
    span_fn: SpanFunction = regex_token_spans,
):
    """Chunk one section.  Windows never cross section boundaries."""

    # Concatenate the section's pages, remembering where each page starts so
    # every chunk can report the pages it touches.
    text_parts = []
    page_starts = []          # (char_offset, page_number)
    offset = 0

    for page_number, part in section.parts:
        page_starts.append((offset, page_number))
        text_parts.append(part)
        offset += len(part) + 1       # +1 for the joining space

    text = " ".join(text_parts)

    spans = span_fn(text)

    chunks = []
    index = first_index

    for start_tok, end_tok in window_spans(
        len(spans),
        config.chunk_tokens,
        config.overlap_tokens,
    ):
        char_start = spans[start_tok][0]
        char_end = spans[end_tok - 1][1]

        chunk_text = text[char_start:char_end].strip()

        if not chunk_text:
            continue

        chunks.append(
            TextChunk(
                index=index,
                text=chunk_text,
                section=section.title,
                page_start=_page_at(page_starts, char_start),
                page_end=_page_at(page_starts, max(char_end - 1, char_start)),
                token_count=end_tok - start_tok,
            )
        )

        index += 1

    return chunks


def _page_at(page_starts, char_offset):
    page = page_starts[0][1]

    for start, number in page_starts:
        if start <= char_offset:
            page = number
        else:
            break

    return page


def chunk_paper(
    pages,
    config=ChunkConfig(),
    span_fn: SpanFunction = regex_token_spans,
    skip_sections: Sequence[str] = DEFAULT_SKIP_SECTIONS,
):
    """
    Full pipeline for one paper: ``pages`` -> list of ``TextChunk``.

    ``pages`` is ``[(page_number, raw_text_with_newlines), ...]``.
    """

    chunks: List[TextChunk] = []

    for section in detect_sections(pages):

        if is_skipped(section.title, skip_sections):
            continue

        chunks.extend(
            chunk_section(
                section,
                config,
                first_index=len(chunks),
                span_fn=span_fn,
            )
        )

    return chunks


def extract_raw_pages(pdf_path):
    """
    Extract page text WITH line breaks (needed for heading detection).

    ``fulltext_service.extract_pdf_pages`` collapses whitespace, which is
    right for production chunks but removes the line structure headings need.
    """

    import fitz  # PyMuPDF

    pages = []

    with fitz.open(pdf_path) as document:
        for number, page in enumerate(document, start=1):
            text = page.get_text("text") or ""
            if text.strip():
                pages.append((number, text))

    return pages