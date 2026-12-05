# API

All responses are JSON. Pages (`/search`, `/ask`, `/research`, ...) are unchanged and documented by the UI.

POST endpoints are CSRF-protected like the rest of the app: send the token (embedded in every page as `csrf_token`) in an `X-CSRFToken` header, with the session cookie. GET endpoints need no token. `login required` means the session cookie from `/login`.

## GET /api/status
System status; every section fails independently.
```json
{"vector_backend": "faiss", "mysql": {"papers": 35000},
 "faiss": {"vectors": 35000, "dimension": 384, "model": "BAAI/bge-small-en-v1.5"},
 "qdrant": {"available": true, "papers": 35000, "chunks": 171},
 "gpu": {"cuda": true, "name": "..."}}
```
(Illustrative shape; real values depend on your machine.)

## GET /api/search
`q` (required, <= 1000 chars) `k` (1-50, default 10) `backend` (`faiss`|`qdrant`) `year_min` `year_max` (1991-2100) `category` (repeatable)

Returns `{query, backend, fallback, latency_ms, count, results:[{id,title,authors,categories,update_date,abstract,url,score}]}`.
`fallback: true` means Qdrant was requested but FAISS answered. Year/category filters work on both backends.
Errors: `400` for a missing/invalid parameter.

## GET /api/papers/<id>
One paper's metadata. `404` if unknown.

## POST /api/ask
Body: `{"question": "...", "retrieval_mode": "hybrid|dense|bm25" (optional), "backend": "faiss|qdrant" (optional)}`
Returns `{answer, is_answer, retrieval_mode, backend, used_fulltext, timings_ms:{retrieval,fulltext,llm,total}, sources:[{n,id,title,...}]}`.
`is_answer: false` means the text is a refusal / "no relevant papers" / outage message. Limit: 20 per hour. `400` invalid input, `429` rate limit.

## POST /api/research  (login required)
Body: `{"question": "...", "filters": {"year_min": 2020, "year_max": 2024, "categories": ["cs.LG"]}}`
Runs the LangGraph agent (see `LANGGRAPH_WORKFLOW.md`). Returns:
`report` (markdown with `[n]` citations and a reference list), `understanding`, `plan`, `papers`, `analyses`, `verification` (`checked`, `supported`, `dropped`, `rate`), `gaps`, `comparison`, `references`, `citation_check`, `trace` (node, status, ms), `errors`, `degraded`, `total_ms`.
Limit: 5 per hour. `401` not logged in, `400` question shorter than 8 characters.

## GET /api/compare  (login required)
`paper1`, `paper2` -> `{paper1, paper2, comparison, latency_ms}`.
