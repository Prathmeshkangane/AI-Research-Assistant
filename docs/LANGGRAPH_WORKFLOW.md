# LangGraph research workflow

Source: `services/research_agent.py`. The diagram below is generated from the compiled graph
(`python -c "from services import research_agent as r; print(r.workflow_mermaid())"`), not drawn by hand.

```mermaid
---
config:
  flowchart:
    curve: linear
---
graph TD;
	__start__([<p>__start__</p>]):::first
	understand(understand)
	plan(plan)
	retrieve(retrieve)
	broaden(broaden)
	no_results(no_results)
	analyze(analyze)
	verify(verify)
	gaps(gaps)
	compare(compare)
	report(report)
	cite(cite)
	__end__([<p>__end__</p>]):::last
	__start__ --> understand;
	analyze --> verify;
	broaden --> retrieve;
	compare --> report;
	gaps --> compare;
	plan --> retrieve;
	report --> cite;
	retrieve -.-> analyze;
	retrieve -.-> broaden;
	retrieve -.-> no_results;
	understand --> plan;
	verify --> gaps;
	cite --> __end__;
	no_results --> __end__;
	classDef default fill:#f2f0ff,line-height:1.2
	classDef first fill-opacity:0
	classDef last fill:#bfb6fc
```

## Nodes

| Node | What it does | LLM call | If it fails |
|---|---|---|---|
| `understand` | Intent (survey / compare / gap / explain), topic, up to 3 sub-questions, optional year / category filters | yes | falls back to the raw question |
| `plan` | Up to 4 self-contained search queries with a purpose each | yes | one query per sub-question |
| `retrieve` | Hybrid BGE + BM25 (Qdrant or FAISS) per query, de-duplicated, numbered `[1]..[8]` | no | recorded; goes to `no_results` |
| `broaden` | Used once when fewer than 2 papers were found: drops filters, adds the original question | no | - |
| `no_results` | Ends with an honest "nothing found" message | no | - |
| `analyze` | Contribution / method / findings / limitations per paper, **abstract only** | yes (one call for all papers) | empty analysis |
| `verify` | Each extracted claim is checked against the paper abstract; unsupported claims are dropped | yes | marked "skipped", claims kept but flagged in the report |
| `gaps` | Research gaps; each must cite papers that exist | yes | no gaps |
| `compare` | Per-paper approach / strength / weakness plus a summary (skipped for one paper) | yes | no comparison |
| `report` | Markdown report using only verified material | yes | structured fallback report is generated without the LLM |
| `cite` | Removes citations that point to non-existent sources, appends the reference list and a note on degraded steps | no | - |

## Guarantees (each covered by a test in `tests/test_phase4_research_agent.py`)

- A node failure never aborts the run; the report states which steps were degraded.
- Citation numbers outside `1..N` never reach the user.
- Gaps and comparison rows that cite papers that were not retrieved are discarded.
- Questions shorter than 8 characters are rejected; long ones are truncated to 600 characters.
- About 7 Gemini calls per question on the happy path. The route is limited to 5 requests per hour per client.

## Limits

Analysis uses abstracts, not full text. Claim verification is an LLM judging an LLM, so it reduces but does not remove errors.
