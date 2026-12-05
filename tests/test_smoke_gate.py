"""
Smoke gate: cheap structural checks that catch the regressions we actually hit.

1. Every import in the repository resolves (a missing file such as
   evaluation/retrieval_metrics.py or scripts/qdrant_sync.py fails here, not at 2 a.m.).
2. The app imports, every blueprint is registered and every page renders.
3. Every script path mentioned in the docs exists.
4. No secrets file is tracked by git.

No network, database server, GPU or API key is needed.
"""

import ast
import importlib.util
import os
import re

import pytest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

SKIP_DIRS = {"venv", ".venv", "__pycache__", ".git", "node_modules", "results", "mlruns", "mlartifacts"}

# Imported on purpose only when installed, or replaced by fakes in tests/conftest.py.
OPTIONAL = {"sentence_transformers", "fastembed", "onnxruntime", "tokenizers", "torch", "transformers"}


def python_files():
    for folder, dirs, files in os.walk(ROOT):
        dirs[:] = [d for d in dirs if d not in SKIP_DIRS and not d.startswith(".")]

        for name in files:
            if name.endswith(".py"):
                yield os.path.join(folder, name)


def local_roots():
    """Top-level names that belong to this repository."""

    roots = set()

    for entry in os.listdir(ROOT):
        path = os.path.join(ROOT, entry)

        if entry.endswith(".py"):
            roots.add(entry[:-3])
        elif os.path.isdir(path) and entry not in SKIP_DIRS and not entry.startswith("."):
            roots.add(entry)

    return roots


def script_modules():
    """Module names that scripts/tests import by adding their folder to sys.path."""

    names = set()

    for folder in ("scripts", "evaluation", "tests"):
        path = os.path.join(ROOT, folder)

        if os.path.isdir(path):
            names |= {f[:-3] for f in os.listdir(path) if f.endswith(".py")}

    return names


def resolves_locally(module, importing_file, roots):
    parts = module.split(".")

    if len(parts) == 1 and parts[0] in script_modules():
        return True

    base = ROOT if parts[0] in roots else os.path.dirname(importing_file)
    rel = os.path.join(*parts)

    return os.path.isfile(os.path.join(base, rel + ".py")) or os.path.isdir(os.path.join(base, rel))


def guarded_imports(tree):
    """ids of import nodes that sit inside ``try: ... except ImportError``."""

    guarded = set()

    for node in ast.walk(tree):
        if isinstance(node, ast.Try):
            catches = {
                getattr(h.type, "id", getattr(h.type, "attr", "bare")) if h.type else "bare"
                for h in node.handlers
            }

            if catches & {"ImportError", "ModuleNotFoundError", "Exception", "bare"}:
                for inner in ast.walk(ast.Module(body=node.body, type_ignores=[])):
                    if isinstance(inner, (ast.Import, ast.ImportFrom)):
                        guarded.add(id(inner))

    return guarded


def unresolved_imports():
    roots = local_roots()
    problems = []

    for path in python_files():
        with open(path, encoding="utf-8", errors="replace") as handle:
            tree = ast.parse(handle.read(), filename=path)

        skip = guarded_imports(tree)

        for node in ast.walk(tree):
            if id(node) in skip:
                continue

            if isinstance(node, ast.Import):
                names = [alias.name for alias in node.names]
            elif isinstance(node, ast.ImportFrom) and node.level == 0 and node.module:
                names = [node.module]
            else:
                continue

            for name in names:
                first = name.split(".")[0]

                if first in OPTIONAL:
                    continue

                if resolves_locally(name, path, roots):
                    continue

                if first in roots:
                    problems.append(f"{os.path.relpath(path, ROOT)}: '{name}' is not a file or package in the repo")
                elif importlib.util.find_spec(first) is None:
                    problems.append(f"{os.path.relpath(path, ROOT)}: '{name}' is neither local nor installed")

    return problems


def test_every_import_resolves():
    problems = unresolved_imports()
    assert not problems, "Unresolved imports:\n  " + "\n  ".join(problems)


def test_app_imports_and_blueprints_are_registered(client):
    from app import app

    registered = set(app.blueprints)
    expected = {"auth", "search", "history", "saved", "saved_papers", "compare", "summarize", "api", "research"}

    assert expected <= registered, f"missing blueprints: {expected - registered}"


def test_core_pages_render_or_redirect(client):
    for url in ("/", "/login", "/search", "/healthz"):
        assert client.get(url).status_code == 200, url


def test_documented_scripts_exist():
    pattern = re.compile(r"python\s+((?:scripts|evaluation)/[\w./-]+\.py)")
    missing = set()

    for doc in ("README.md", os.path.join("docs", "RUNBOOK.md"), os.path.join("docs", "MLFLOW_GUIDE.md")):
        path = os.path.join(ROOT, doc)

        if not os.path.exists(path):
            continue

        with open(path, encoding="utf-8") as handle:
            for script in pattern.findall(handle.read()):
                if not os.path.exists(os.path.join(ROOT, script)):
                    missing.add(f"{doc} -> {script}")

    assert not missing, "Docs mention scripts that do not exist:\n  " + "\n  ".join(sorted(missing))


def test_no_secrets_file_is_tracked_by_git():
    import subprocess

    try:
        tracked = subprocess.run(["git", "ls-files"], cwd=ROOT, capture_output=True, text=True, timeout=20)
    except Exception:
        pytest.skip("git not available")

    if tracked.returncode != 0:
        pytest.skip("not a git checkout")

    bad = [f for f in tracked.stdout.split() if f == ".env" or (f.startswith(".env.") and f != ".env.example")]
    assert not bad, f"secrets files are tracked by git: {bad}"