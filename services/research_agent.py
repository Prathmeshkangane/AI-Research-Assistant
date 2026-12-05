"""
LangGraph agentic research workflow (Phase 4).

    question
      -> understand   (intent, topic, sub-questions, optional year/category filters)
      -> plan         (search steps)
      -> retrieve     (hybrid BGE + BM25 over Qdrant/FAISS, de-duplicated)
            |-- too few papers --> broaden --> retrieve   (one retry)
            |-- nothing found  --> no_results --> END
      -> analyze      (per-paper contribution / method / findings / limitations)
      -> verify       (every claim checked against the paper's abstract)
      -> gaps         (research gaps, only from verified claims)
      -> compare      (side-by-side comparison of the papers)
      -> report       (cited markdown report)
      -> cite         (citation numbers validated, reference list appended)

Everything that touches the outside world is injected, so the graph is unit
tested without Gemini, MySQL or Qdrant:

    build_agent(llm=callable(prompt)->str, retriever=callable(query, top_k, filters)->[paper dict])

Defaults: ``services.llm.generate_text`` and ``rag_service.hybrid_retrieve``
(needs a Flask app context - the route provides one).

Failure model: a node never crashes the run.  Errors are recorded in
``state["errors"]`` and the node returns a degraded but valid result; the
final report always says which steps were degraded.  About 6 Gemini calls
are made per question (understand, plan, analyze, verify, gaps, compare,
report = 7 on the happy path).
"""

from __future__ import annotations

import inspect
import logging
import operator
import re
import time
from typing import Annotated, Any, Callable, Dict, List, Optional, TypedDict

from langgraph.graph import END, START, StateGraph

log = logging.getLogger(__name__)

MAX_PAPERS = 8
PER_QUERY_K = 6
MIN_PAPERS = 2
MAX_STEPS = 4
ABSTRACT_CHARS = 1400
MAX_QUESTION_CHARS = 600


class AgentLLMError(Exception):
    """The LLM call failed (outage, quota, empty or unusable reply)."""


# --------------------------------------------------
# State
# --------------------------------------------------

class AgentState(TypedDict, total=False):
    question: str
    filters: Dict[str, Any]
    understanding: Dict[str, Any]
    plan: List[Dict[str, str]]
    papers: List[Dict[str, Any]]
    analyses: List[Dict[str, Any]]
    claims: List[Dict[str, Any]]
    verification: Dict[str, Any]
    gaps: List[Dict[str, Any]]
    comparison: Dict[str, Any]
    report: str
    references: List[Dict[str, Any]]
    citation_check: Dict[str, Any]
    broadened: bool
    trace: Annotated[List[Dict[str, Any]], operator.add]
    errors: Annotated[List[str], operator.add]


# --------------------------------------------------
# Helpers (pure, tested)
# --------------------------------------------------

_FENCE = re.compile(r"^\s*```(?:json)?\s*|\s*```\s*$", re.IGNORECASE)


def parse_json(text):
    """Parse JSON from model output (fences / surrounding prose tolerated)."""

    import json

    text = _FENCE.sub("", (text or "").strip()).strip()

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

    raise AgentLLMError(f"reply was not valid JSON: {text[:100]!r}")


def paper_to_dict(paper, number):
    return {
        "n": number,
        "id": paper.id,
        "title": " ".join((paper.title or "").split()),
        "authors": " ".join((paper.authors or "").split())[:200],
        "categories": paper.categories or "",
        "year": (str(paper.update_date)[:4] if getattr(paper, "update_date", None) else ""),
        "abstract": " ".join((paper.abstract or "").split()),
    }


def papers_block(papers, with_abstract=True):
    lines = []

    for p in papers:
        lines.append(f"[{p['n']}] {p['title']} (arXiv:{p['id']}, {p['categories']})")

        if with_abstract:
            lines.append(f"    Abstract: {p['abstract'][:ABSTRACT_CHARS]}")

    return "\n".join(lines)


def cited_numbers(text):
    """Every n in ``[n]`` / ``[n, m]`` citations."""

    numbers = []

    for group in re.findall(r"\[(\d+(?:\s*[,;]\s*\d+)*)\]", text or ""):
        numbers += [int(x) for x in re.findall(r"\d+", group)]

    return numbers


def check_citations(text, n_papers):
    """Remove citations that point to no retrieved paper; report what happened."""

    valid = set(range(1, n_papers + 1))
    used = cited_numbers(text)
    invalid = sorted({n for n in used if n not in valid})

    def fix(match):
        nums = [int(x) for x in re.findall(r"\d+", match.group(1))]
        keep = [n for n in nums if n in valid]

        return f"[{', '.join(map(str, keep))}]" if keep else ""

    cleaned = re.sub(r"\[(\d+(?:\s*[,;]\s*\d+)*)\]", fix, text or "")

    return cleaned, {
        "citations_used": len(used),
        "distinct_sources_cited": len({n for n in used if n in valid}),
        "invalid_removed": invalid,
        "uncited_sources": sorted(valid - set(used)),
    }


def clamp_filters(raw):
    """LLM-suggested filters -> safe dict (years 1991-2100, known category shape)."""

    out = {}

    if not isinstance(raw, dict):
        return out

    for key in ("year_min", "year_max"):
        try:
            year = int(raw.get(key))
        except (TypeError, ValueError):
            continue

        if 1991 <= year <= 2100:
            out[key] = year

    cats = raw.get("categories")

    if isinstance(cats, list):
        good = [c for c in cats if isinstance(c, str) and re.fullmatch(r"[a-z\-]+(\.[A-Za-z\-]+)?", c.strip())]

        if good:
            out["categories"] = [c.strip() for c in good][:5]

    if "year_min" in out and "year_max" in out and out["year_min"] > out["year_max"]:
        del out["year_min"], out["year_max"]

    return out


# --------------------------------------------------
# Graph construction
# --------------------------------------------------

def default_llm():
    from services.llm import FAILURE_MESSAGES, generate_text

    def call(prompt, json_mode=False):
        text = generate_text(prompt, json_mode=json_mode)

        if text in FAILURE_MESSAGES:
            raise AgentLLMError("the language model is unavailable or rate-limited")

        return text

    return call


def default_retriever():
    from services import rag_service as rag
    from services import vector_store as vs

    def retrieve(query, top_k, filters):
        search_filters = vs.SearchFilters(**filters) if filters else None

        return rag.hybrid_retrieve(query, top_k=top_k, filters=search_filters)

    return retrieve


def build_agent(llm: Optional[Callable[[str], str]] = None,
                retriever: Optional[Callable] = None):
    """Compile the LangGraph workflow.  ``agent.invoke({"question": ...})``."""

    llm = llm or default_llm()
    retriever = retriever or default_retriever()

    # Test doubles are callable(prompt); the real LLM also accepts json_mode.
    try:
        _json_mode_ok = "json_mode" in inspect.signature(llm).parameters
    except (TypeError, ValueError):
        _json_mode_ok = False

    def ask_json(prompt):
        """Ask for JSON (native JSON mode when available); one repair retry."""

        def call(p):
            return llm(p, json_mode=True) if _json_mode_ok else llm(p)

        try:
            return parse_json(call(prompt))
        except AgentLLMError as exc:
            if "not valid JSON" not in str(exc):
                raise

            log.warning("agent JSON reply invalid, retrying once: %s", exc)

            return parse_json(call(
                prompt + "\n\nIMPORTANT: your previous reply was not valid JSON. "
                "Reply again with ONLY one complete, valid JSON object. No markdown, no commentary."
            ))

    def step(name):
        """Time the node, record it in the trace, and never let it raise."""

        def decorator(fn):
            def run(state):
                started = time.perf_counter()
                status, update = "ok", {}

                try:
                    update = fn(state) or {}
                except Exception as exc:
                    status = "degraded"
                    log.warning("agent node %s degraded: %s", name, exc)
                    update = {"errors": [f"{name}: {type(exc).__name__}: {str(exc)[:160]}"]}
                    update.update(DEGRADED.get(name, lambda s: {})(state))

                update["trace"] = [{
                    "node": name, "status": status,
                    "ms": round((time.perf_counter() - started) * 1000, 1),
                }]

                return update

            return run

        return decorator

    # Safe fallbacks used when a node fails.
    DEGRADED = {
        "understand": lambda s: {"understanding": {"intent": "explain", "topic": s["question"],
                                                   "sub_questions": [s["question"]]}},
        "plan": lambda s: {"plan": [{"query": q, "purpose": "answer the question"}
                                    for q in (s.get("understanding", {}).get("sub_questions")
                                              or [s["question"]])[:MAX_STEPS]]},
        "analyze": lambda s: {"analyses": [], "claims": []},
        "verify": lambda s: {"verification": {"checked": 0, "supported": 0, "dropped": 0,
                                              "status": "skipped (judge unavailable)"}},
        "gaps": lambda s: {"gaps": []},
        "compare": lambda s: {"comparison": {}},
    }

    @step("understand")
    def understand(state):
        data = ask_json(
            "You help plan a literature search. Reply with ONLY JSON:\n"
            '{"intent": "survey|compare|gap|explain", "topic": "short topic", '
            '"sub_questions": ["up to 3 focused questions"], '
            '"year_min": null, "year_max": null, "categories": []}\n'
            "Set year_min/year_max or categories ONLY if the question explicitly asks for them "
            "(categories look like cs.LG).\n\nQuestion: " + state["question"]
        )

        subs = [s.strip() for s in data.get("sub_questions", []) if isinstance(s, str) and s.strip()][:3]
        filters = {**clamp_filters(data), **state.get("filters", {})}

        return {
            "understanding": {
                "intent": data.get("intent") if data.get("intent") in ("survey", "compare", "gap", "explain") else "explain",
                "topic": str(data.get("topic") or state["question"])[:200],
                "sub_questions": subs or [state["question"]],
            },
            "filters": filters,
        }

    @step("plan")
    def plan(state):
        u = state["understanding"]
        data = ask_json(
            "Plan a literature search over an arXiv paper database. Reply with ONLY JSON:\n"
            '{"steps": [{"query": "search query", "purpose": "why"}]}\n'
            f"Use at most {MAX_STEPS} steps; queries must be self-contained keyword-rich phrases.\n"
            "If the topic is a short or definitional question (for example 'what are transformers?'), "
            "include a query for the foundational paper and its core mechanism, and one for a survey "
            "or overview, instead of only narrow variants.\n"
            f"Topic: {u['topic']}\nIntent: {u['intent']}\nSub-questions: {u['sub_questions']}"
        )

        steps = [
            {"query": str(s["query"]).strip()[:300], "purpose": str(s.get("purpose", ""))[:200]}
            for s in data.get("steps", [])
            if isinstance(s, dict) and str(s.get("query", "")).strip()
        ][:MAX_STEPS]

        if not steps:
            raise AgentLLMError("planner returned no usable steps")

        # Definitional / survey questions: make sure one query targets overviews.
        if u["intent"] in ("explain", "survey") and not any("survey" in s["query"].lower() or
                                                            "overview" in s["query"].lower() for s in steps):
            survey = {"query": f"{u['topic']} survey overview"[:300], "purpose": "find overview papers"}
            steps = steps[:MAX_STEPS - 1] + [survey]

        return {"plan": steps}

    @step("retrieve")
    def retrieve(state):
        filters = {} if state.get("broadened") else state.get("filters", {})
        queries = [s["query"] for s in state["plan"]]

        if state.get("broadened"):
            queries = [state["question"]] + queries

        seen, papers = set(), []

        for query in queries:
            for paper in retriever(query, PER_QUERY_K, filters or None):
                if paper.id in seen:
                    continue

                seen.add(paper.id)
                papers.append(paper_to_dict(paper, len(papers) + 1))

                if len(papers) >= MAX_PAPERS:
                    break

            if len(papers) >= MAX_PAPERS:
                break

        return {"papers": papers}

    @step("broaden")
    def broaden(state):
        return {"broadened": True}

    @step("no_results")
    def no_results(state):
        return {
            "report": "No relevant papers were found for this question in the indexed collection, "
                      "so no report was generated. Try rephrasing or removing year/category constraints.",
            "references": [], "analyses": [], "claims": [], "gaps": [], "comparison": {},
            "citation_check": {"citations_used": 0, "distinct_sources_cited": 0,
                               "invalid_removed": [], "uncited_sources": []},
        }

    @step("analyze")
    def analyze(state):
        data = ask_json(
            "Analyse each paper using ONLY its abstract. Reply with ONLY JSON:\n"
            '{"papers": [{"n": 1, "contribution": "...", "method": "...", "findings": "...", '
            '"limitations": "... or \'not stated\'"}]}\n'
            "Each field is one short sentence. Do not add facts that are not in the abstract.\n\n"
            + papers_block(state["papers"])
        )

        valid = {p["n"] for p in state["papers"]}
        analyses, claims = [], []

        for item in data.get("papers", []):
            try:
                n = int(item["n"])
            except (KeyError, TypeError, ValueError):
                continue

            if n not in valid:
                continue

            entry = {"n": n, **{k: str(item.get(k, "")).strip()[:400]
                                for k in ("contribution", "method", "findings", "limitations")}}
            analyses.append(entry)

            for field in ("contribution", "method", "findings"):
                if entry[field]:
                    claims.append({"n": n, "field": field, "text": entry[field]})

        if not analyses:
            raise AgentLLMError("analysis produced nothing usable")

        return {"analyses": analyses, "claims": claims}

    @step("verify")
    def verify(state):
        claims = state.get("claims", [])

        if not claims:
            return {"verification": {"checked": 0, "supported": 0, "dropped": 0,
                                     "status": "skipped (no claims to check)"}}

        by_n = {p["n"]: p for p in state["papers"]}

        listing = "\n".join(f"{i}. [paper {c['n']}] {c['text']}" for i, c in enumerate(claims, 1))
        data = ask_json(
            "For each numbered claim decide whether the cited paper's abstract SUPPORTS it. "
            'Reply with ONLY JSON: {"verdicts": [{"i": 1, "supported": true}]}\n\n'
            "ABSTRACTS\n" + papers_block(state["papers"]) + "\n\nCLAIMS\n" + listing
        )

        verdicts = {}

        for v in data.get("verdicts", []):
            try:
                verdicts[int(v["i"])] = bool(v["supported"])
            except (KeyError, TypeError, ValueError):
                continue

        kept = [c for i, c in enumerate(claims, 1) if verdicts.get(i, False) and c["n"] in by_n]
        dropped = len(claims) - len(kept)

        # Only verified claims survive into the report.
        supported_by_n = {}
        for c in kept:
            supported_by_n.setdefault(c["n"], {})[c["field"]] = c["text"]

        analyses = []
        for a in state.get("analyses", []):
            ok = supported_by_n.get(a["n"], {})
            analyses.append({**a, **{f: (a[f] if f in ok else "") for f in ("contribution", "method", "findings")}})

        return {
            "claims": kept, "analyses": analyses,
            "verification": {"checked": len(claims), "supported": len(kept), "dropped": dropped,
                             "rate": round(len(kept) / len(claims), 3) if claims else None,
                             "status": "ok"},
        }

    def verified_summary(state):
        lines = []

        for a in state.get("analyses", []):
            parts = [f"{k}: {a[k]}" for k in ("contribution", "method", "findings", "limitations") if a.get(k)]

            if parts:
                lines.append(f"[{a['n']}] " + " | ".join(parts))

        return "\n".join(lines) or "(no verified claims)"

    @step("gaps")
    def gaps(state):
        if not state.get("analyses"):
            return {"gaps": []}

        data = ask_json(
            "From the VERIFIED paper summaries below, identify research gaps: questions the papers leave "
            "open, limitations shared by several papers, or untested settings. Reply with ONLY JSON:\n"
            '{"gaps": [{"gap": "...", "evidence": [1, 2], "direction": "suggested next step"}]}\n'
            "Every gap must cite at least one paper number in evidence. At most 4 gaps.\n\n"
            + verified_summary(state)
        )

        valid = {p["n"] for p in state["papers"]}
        out = []

        for g in data.get("gaps", []):
            ev = [int(n) for n in g.get("evidence", []) if str(n).isdigit() and int(n) in valid]

            if g.get("gap") and ev:
                out.append({"gap": str(g["gap"])[:400], "evidence": ev,
                            "direction": str(g.get("direction", ""))[:300]})

        return {"gaps": out[:4]}

    @step("compare")
    def compare(state):
        if len(state["papers"]) < 2 or not state.get("analyses"):
            return {"comparison": {}}

        data = ask_json(
            "Compare the papers using ONLY the verified summaries. Reply with ONLY JSON:\n"
            '{"rows": [{"n": 1, "approach": "...", "strength": "...", "weakness": "..."}], '
            '"summary": "2-3 sentences on how the approaches differ"}\n\n' + verified_summary(state)
        )

        valid = {p["n"] for p in state["papers"]}
        rows = []

        for r in data.get("rows", []):
            try:
                n = int(r["n"])
            except (KeyError, TypeError, ValueError):
                continue

            if n in valid:
                rows.append({"n": n, **{k: str(r.get(k, ""))[:250] for k in ("approach", "strength", "weakness")}})

        return {"comparison": {"rows": rows, "summary": str(data.get("summary", ""))[:700]}}

    def fallback_report(state):
        topic = state["understanding"]["topic"]
        lines = [f"# Research report: {topic}", ""]

        analyses = [a for a in state.get("analyses", [])
                    if any(a.get(k) for k in ("contribution", "method", "findings"))]

        if not analyses:
            lines += [
                "_The analysis step was unavailable, so no verified findings, comparison or research gaps "
                "could be produced for this question. The papers below were retrieved for it; "
                "open them directly or try again in a minute._",
                "",
            ]
            for p in state.get("papers", []):
                lines.append(f"- {p['title']} [{p['n']}]")

            return "\n".join(lines)

        lines += ["_The report-writing step was unavailable; this is a structured summary of the verified analysis._", ""]

        for a in analyses:
            parts = [a[k] for k in ("contribution", "findings") if a.get(k)]

            if parts:
                lines.append(f"- {' '.join(parts)} [{a['n']}]")

        for g in state.get("gaps", []):
            lines.append(f"- Gap: {g['gap']} " + "".join(f"[{n}]" for n in g["evidence"]))

        return "\n".join(lines)

    @step("report")
    def report(state):
        if not any(a.get(k) for a in state.get("analyses", []) for k in ("contribution", "method", "findings")):
            raise AgentLLMError("no verified material to write a report from")

        gaps_text = "\n".join(f"- {g['gap']} (papers {g['evidence']}); direction: {g['direction']}"
                              for g in state.get("gaps", [])) or "(none identified)"
        comp = state.get("comparison", {})
        comp_text = comp.get("summary", "") + "\n" + "\n".join(
            f"[{r['n']}] approach: {r['approach']}; strength: {r['strength']}; weakness: {r['weakness']}"
            for r in comp.get("rows", []))

        text = llm(
            "Write a concise research report in Markdown answering the question, using ONLY the verified "
            "material below. Every factual sentence must end with a citation like [1] or [1, 3] that refers "
            "to the numbered papers. Never cite a number that is not listed. Do not invent results.\n"
            "Sections: ## Summary, ## Key findings, ## Comparison of approaches, ## Research gaps, ## Limitations of this report.\n"
            "If material for a section is missing, say so briefly instead of guessing.\n\n"
            f"QUESTION: {state['question']}\n\nPAPERS\n{papers_block(state['papers'], with_abstract=False)}\n\n"
            f"VERIFIED SUMMARIES\n{verified_summary(state)}\n\nCOMPARISON\n{comp_text}\n\nGAPS\n{gaps_text}"
        )

        return {"report": text.strip()}

    @step("cite")
    def cite(state):
        text = state.get("report") or fallback_report(state)
        cleaned, check = check_citations(text, len(state["papers"]))

        refs = [{"n": p["n"], "arxiv_id": p["id"], "title": p["title"], "authors": p["authors"],
                 "year": p["year"], "url": f"https://arxiv.org/abs/{p['id']}"} for p in state["papers"]]

        notes = []

        if state.get("errors"):
            notes.append("Some steps ran in degraded mode: " + "; ".join(e.split(":")[0] for e in state["errors"]) + ".")

        v = state.get("verification", {})

        if v.get("checked"):
            notes.append(f"{v['supported']} of {v['checked']} extracted claims were supported by the abstracts "
                         "and used; the rest were dropped.")

        notes.append("Analysis is based on abstracts, not full text.")

        references = "\n".join(f"{r['n']}. {r['title']} - arXiv:{r['arxiv_id']} ({r['url']})" for r in refs)
        final = cleaned + "\n\n## References\n" + references + "\n\n_" + " ".join(notes) + "_"

        return {"report": final, "references": refs, "citation_check": check}

    def after_retrieve(state):
        n = len(state.get("papers", []))

        if n >= MIN_PAPERS:
            return "analyze"

        if not state.get("broadened"):
            return "broaden"

        return "analyze" if n >= 1 else "no_results"

    graph = StateGraph(AgentState)

    for name, fn in (("understand", understand), ("plan", plan), ("retrieve", retrieve),
                     ("broaden", broaden), ("no_results", no_results), ("analyze", analyze),
                     ("verify", verify), ("gaps", gaps), ("compare", compare),
                     ("report", report), ("cite", cite)):
        graph.add_node(name, fn)

    graph.add_edge(START, "understand")
    graph.add_edge("understand", "plan")
    graph.add_edge("plan", "retrieve")
    graph.add_conditional_edges("retrieve", after_retrieve,
                                {"analyze": "analyze", "broaden": "broaden", "no_results": "no_results"})
    graph.add_edge("broaden", "retrieve")
    graph.add_edge("no_results", END)

    for a, b in (("analyze", "verify"), ("verify", "gaps"), ("gaps", "compare"),
                 ("compare", "report"), ("report", "cite")):
        graph.add_edge(a, b)

    graph.add_edge("cite", END)

    return graph.compile()


def run_research(question, filters=None, llm=None, retriever=None):
    """Validate input, run the graph, return a JSON-serialisable result dict."""

    question = " ".join((question or "").split())[:MAX_QUESTION_CHARS]

    if len(question) < 8:
        raise ValueError("Please ask a research question of at least a few words.")

    started = time.perf_counter()
    agent = build_agent(llm=llm, retriever=retriever)
    state = agent.invoke({"question": question, "filters": clamp_filters(filters or {}),
                          "trace": [], "errors": []})

    return {
        "question": question,
        "report": state.get("report", ""),
        "understanding": state.get("understanding", {}),
        "plan": state.get("plan", []),
        "papers": [{k: p[k] for k in ("n", "id", "title", "authors", "categories", "year")}
                   for p in state.get("papers", [])],
        "analyses": state.get("analyses", []),
        "verification": state.get("verification", {}),
        "gaps": state.get("gaps", []),
        "comparison": state.get("comparison", {}),
        "references": state.get("references", []),
        "citation_check": state.get("citation_check", {}),
        "trace": state.get("trace", []),
        "errors": state.get("errors", []),
        "degraded": bool(state.get("errors")),
        "total_ms": round((time.perf_counter() - started) * 1000, 1),
    }


def workflow_mermaid():
    """Mermaid source of the compiled graph (used for docs/LANGGRAPH_WORKFLOW.md)."""

    return build_agent(llm=lambda p: "{}", retriever=lambda q, k, f: []).get_graph().draw_mermaid()
