"""
Smoke test for a RUNNING stack (docker compose up, or python app.py).

    python scripts/smoke_test_stack.py                         # http://localhost:5000
    python scripts/smoke_test_stack.py --url http://localhost:5000 --mlflow http://localhost:5001 --qdrant http://localhost:6333

Checks liveness, readiness, /api/status (35,000 papers in MySQL and Qdrant,
Qdrant reachable), one real search, MLflow and Qdrant health.  Exit code 0
only when everything passes.  Uses only the standard library.
"""

import argparse
import json
import sys
import urllib.error
import urllib.parse
import urllib.request


def get(url, timeout=30):
    with urllib.request.urlopen(url, timeout=timeout) as response:
        return response.status, response.read().decode("utf-8")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--url", default="http://localhost:5000")
    parser.add_argument("--mlflow", default=None)
    parser.add_argument("--qdrant", default=None)
    parser.add_argument("--expected", type=int, default=35000)
    args = parser.parse_args()

    results = []

    def check(name, fn):
        try:
            detail = fn()
            results.append((name, True, detail or ""))
        except Exception as exc:
            results.append((name, False, f"{type(exc).__name__}: {str(exc)[:150]}"))

    def expect(cond, message):
        if not cond:
            raise AssertionError(message)

    check("liveness /healthz", lambda: expect(get(args.url + "/healthz")[0] == 200, "not 200"))
    check("readiness /readyz", lambda: expect(get(args.url + "/readyz")[0] == 200, "database not ready"))

    status = {}

    def api_status():
        nonlocal status
        status = json.loads(get(args.url + "/api/status")[1])
        expect(status["mysql"].get("papers") == args.expected, f"MySQL papers = {status['mysql']}")
        return f"MySQL {status['mysql']['papers']} papers, backend {status['vector_backend']}"

    check("/api/status MySQL count", api_status)

    check("FAISS index loaded", lambda: expect(status.get("faiss", {}).get("vectors") == args.expected,
                                               f"FAISS vectors = {status.get('faiss')}"))
    check("Qdrant count", lambda: expect(status.get("qdrant", {}).get("papers") == args.expected,
                                         f"Qdrant = {status.get('qdrant')}"))

    def search():
        query = urllib.parse.urlencode({"q": "graph neural networks over-smoothing", "k": 3})
        data = json.loads(get(f"{args.url}/api/search?{query}", 60)[1])
        expect(data["count"] == 3, f"expected 3 results, got {data['count']}")
        return f"backend={data['backend']} {data['latency_ms']} ms"

    check("semantic search", search)

    if args.qdrant:
        check("Qdrant server", lambda: expect(get(args.qdrant.rstrip("/") + "/healthz")[0] == 200, "unhealthy"))

    if args.mlflow:
        check("MLflow server", lambda: expect(get(args.mlflow.rstrip("/") + "/health")[0] == 200, "unhealthy"))

    width = max(len(n) for n, _, _ in results)

    for name, ok, detail in results:
        print(f"{'PASS' if ok else 'FAIL'}  {name.ljust(width)}  {detail}")

    sys.exit(0 if all(ok for _, ok, _ in results) else 1)


if __name__ == "__main__":
    main()
