"""Phase 4: every LangGraph node, routing, error handling, full execution."""

import json
from types import SimpleNamespace

import pytest

from services import research_agent as ra


def paper(i):
    return SimpleNamespace(id=f"2001.{i:05d}", title=f"Paper {i} on graph networks", authors=f"Author {i}",
                           categories="cs.LG", update_date=f"20{20 + i % 5}-01-01", abstract=f"Abstract {i} about oversmoothing.")


PAPERS = [paper(i) for i in range(1, 5)]


class Script:
    """Fake LLM: answers by recognising which node's prompt it received."""

    def __init__(self, fail=(), overrides=None):
        self.fail, self.overrides, self.calls = set(fail), overrides or {}, []

    def __call__(self, prompt):
        node = ("understand" if "plan a literature search" in prompt.lower() and "sub_questions" in prompt and "steps" not in prompt else
                "plan" if "Plan a literature search" in prompt else
                "analyze" if "Analyse each paper" in prompt else
                "verify" if "SUPPORTS it" in prompt else
                "gaps" if "identify research gaps" in prompt else
                "compare" if "Compare the papers" in prompt else
                "report" if "Write a concise research report" in prompt else "?")
        self.calls.append(node)

        if node in self.fail:
            raise ra.AgentLLMError(f"{node} down")

        if node in self.overrides:
            return self.overrides[node]

        return {
            "understand": '```json\n{"intent": "gap", "topic": "oversmoothing in GNNs", "sub_questions": ["why do GNNs oversmooth?", "how is it mitigated?"], "year_min": 2018, "year_max": 2024, "categories": ["cs.LG"]}\n```',
            "plan": json.dumps({"steps": [{"query": "oversmoothing graph neural networks", "purpose": "core"}, {"query": "mitigating oversmoothing", "purpose": "fixes"}]}),
            "analyze": json.dumps({"papers": [{"n": n, "contribution": f"c{n}", "method": f"m{n}", "findings": f"f{n}", "limitations": f"l{n}"} for n in range(1, 5)] + [{"n": 99, "contribution": "ghost"}]}),
            "verify": json.dumps({"verdicts": [{"i": i, "supported": i % 4 != 0} for i in range(1, 13)]}),
            "gaps": json.dumps({"gaps": [{"gap": "No study of deep heterophilous graphs", "evidence": [1, 2, 77], "direction": "test on heterophily"}, {"gap": "uncited gap", "evidence": [], "direction": ""}]}),
            "compare": json.dumps({"rows": [{"n": 1, "approach": "a1", "strength": "s1", "weakness": "w1"}, {"n": 42, "approach": "ghost"}], "summary": "They differ."}),
            "report": "## Summary\nOversmoothing limits depth [1]. Residuals help [2, 3]. Made-up claim [9].\n",
        }[node]


def retriever_returning(papers):
    seen = []

    def retrieve(query, top_k, filters):
        seen.append((query, top_k, filters))
        return papers

    retrieve.seen = seen
    return retrieve


def run(llm=None, retriever=None, **kw):
    return ra.run_research("Which research gaps exist in oversmoothing for GNNs?",
                           llm=llm or Script(), retriever=retriever or retriever_returning(PAPERS), **kw)


# ---------------- full run ----------------

def test_full_research_run_executes_every_node_in_order():
    llm = Script()
    result = run(llm)
    assert [t["node"] for t in result["trace"]] == ["understand", "plan", "retrieve", "analyze", "verify", "gaps", "compare", "report", "cite"]
    assert all(t["status"] == "ok" for t in result["trace"])
    assert llm.calls == ["understand", "plan", "analyze", "verify", "gaps", "compare", "report"]
    assert not result["degraded"] and result["errors"] == []


def test_understanding_and_plan_are_used_for_retrieval_with_filters():
    retriever = retriever_returning(PAPERS)
    result = run(retriever=retriever)
    assert result["understanding"]["intent"] == "gap"
    assert [q for q, _, _ in retriever.seen] == ["oversmoothing graph neural networks", "mitigating oversmoothing"]
    assert retriever.seen[0][2] == {"year_min": 2018, "year_max": 2024, "categories": ["cs.LG"]}


def test_papers_are_deduplicated_numbered_and_capped():
    many = [paper(i) for i in range(1, 30)]
    result = run(retriever=retriever_returning(many), llm=Script())
    nums = [p["n"] for p in result["papers"]]
    assert nums == list(range(1, len(nums) + 1)) and len(nums) == ra.MAX_PAPERS
    assert len({p["id"] for p in result["papers"]}) == len(nums)


def test_analysis_ignores_papers_that_were_not_retrieved():
    result = run()
    assert {a["n"] for a in result["analyses"]} == {1, 2, 3, 4}


def test_unsupported_claims_are_dropped_before_the_report():
    result = run()
    v = result["verification"]
    assert v["checked"] == 12 and v["supported"] == 9 and v["dropped"] == 3
    # claim i=4 (paper 2 'findings' ... every 4th) is not supported -> blanked out
    assert any(a["n"] == 2 and a["findings"] == "" for a in result["analyses"]) or any(
        a["findings"] == "" or a["method"] == "" or a["contribution"] == "" for a in result["analyses"])


def test_gaps_and_comparison_drop_invalid_paper_numbers():
    result = run()
    assert result["gaps"] == [{"gap": "No study of deep heterophilous graphs", "evidence": [1, 2], "direction": "test on heterophily"}]
    assert [r["n"] for r in result["comparison"]["rows"]] == [1]


def test_report_citations_are_validated_and_references_listed():
    result = run()
    assert "[9]" not in result["report"]
    assert result["citation_check"]["invalid_removed"] == [9]
    assert "## References" in result["report"] and "arxiv.org/abs/2001.00001" in result["report"]
    assert result["references"][0]["url"] == "https://arxiv.org/abs/2001.00001"
    assert "Analysis is based on abstracts" in result["report"]


# ---------------- routing ----------------

def test_few_results_trigger_one_broadening_retry_without_filters():
    calls = []

    def retriever(q, k, f):
        calls.append((q, f))
        return PAPERS[:1] if f else PAPERS     # filtered search finds 1 paper, unfiltered finds 4

    result = run(retriever=retriever)
    assert [t["node"] for t in result["trace"]].count("retrieve") == 2 and "broaden" in [t["node"] for t in result["trace"]]
    assert any(f is None for _, f in calls) and len(result["papers"]) == 4


def test_no_papers_ends_cleanly_without_calling_analysis_nodes():
    llm = Script()
    result = run(llm, retriever=retriever_returning([]))
    assert "No relevant papers" in result["report"] and result["references"] == []
    assert [t["node"] for t in result["trace"]][-1] == "no_results"
    assert llm.calls == ["understand", "plan"]


def test_single_paper_still_produces_a_report_and_skips_comparison():
    llm = Script()
    result = run(llm, retriever=retriever_returning(PAPERS[:1]))
    assert result["papers"] and "compare" not in llm.calls   # nothing to compare: no LLM call is spent
    assert result["comparison"] == {}


# ---------------- error handling: each node degrades, the run completes ----------------

@pytest.mark.parametrize("node", ["understand", "plan", "analyze", "verify", "gaps", "compare", "report"])
def test_llm_failure_in_any_node_degrades_but_completes(node):
    result = run(Script(fail={node}))
    assert result["report"] and "## References" in result["report"]
    assert result["degraded"] and any(e.startswith(node) for e in result["errors"])
    statuses = {t["node"]: t["status"] for t in result["trace"]}
    assert statuses[node] == "degraded" and statuses["cite"] == "ok"
    assert "degraded mode" in result["report"]


def test_report_failure_falls_back_to_a_structured_report_with_citations():
    result = run(Script(fail={"report"}))
    assert "structured summary" in result["report"] and "[1]" in result["report"]


def test_invalid_json_from_the_llm_is_handled_like_a_failure():
    result = run(Script(overrides={"gaps": "I could not do that"}))
    assert result["gaps"] == [] and any(e.startswith("gaps") for e in result["errors"])


def test_total_llm_outage_still_returns_a_report():
    result = run(Script(fail={"understand", "plan", "analyze", "verify", "gaps", "compare", "report"}))
    assert result["papers"] and result["report"] and result["degraded"]


def test_retriever_exception_is_contained():
    def broken(q, k, f):
        raise RuntimeError("qdrant and faiss both down")
    result = run(retriever=broken)
    assert any(e.startswith("retrieve") for e in result["errors"])
    assert "No relevant papers" in result["report"]


# ---------------- helpers ----------------

def test_input_validation():
    with pytest.raises(ValueError):
        ra.run_research("hi", llm=Script(), retriever=retriever_returning([]))
    long = ra.run_research("x " * 1000, llm=Script(), retriever=retriever_returning(PAPERS))
    assert len(long["question"]) <= ra.MAX_QUESTION_CHARS


def test_clamp_filters_rejects_nonsense():
    assert ra.clamp_filters({"year_min": 1800, "year_max": "abc", "categories": ["cs.LG", "DROP TABLE;", 3]}) == {"categories": ["cs.LG"]}
    assert ra.clamp_filters({"year_min": 2024, "year_max": 2020}) == {}
    assert ra.clamp_filters("junk") == {}


def test_user_supplied_filters_override_model_filters():
    retriever = retriever_returning(PAPERS)
    run(retriever=retriever, filters={"year_min": 2022})
    assert retriever.seen[0][2]["year_min"] == 2022


def test_check_citations():
    text, info = ra.check_citations("a [1]. b [2, 7]. c [8].", 3)
    assert text == "a [1]. b [2]. c ." and info["invalid_removed"] == [7, 8] and info["uncited_sources"] == [3]


def test_parse_json_variants():
    assert ra.parse_json('```json\n{"a":1}\n```') == {"a": 1}
    assert ra.parse_json('text {"a":[1]} more') == {"a": [1]}
    with pytest.raises(ra.AgentLLMError):
        ra.parse_json("nope")


def test_graph_diagram_contains_all_nodes():
    mermaid = ra.workflow_mermaid()
    for node in ("understand", "plan", "retrieve", "broaden", "no_results", "analyze", "verify", "gaps", "compare", "report", "cite"):
        assert node in mermaid
