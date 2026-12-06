"""Relaxed AST code extractor and isolated subprocess Python grader."""
import ast
import json
import math
import os
import re
import resource
import subprocess
import sys
from pathlib import Path

ALLOWED_IMPORTS = {
    "bisect", "cmath", "collections", "copy", "decimal", "fractions",
    "functools", "hashlib", "heapq", "itertools", "json", "math",
    "operator", "random", "re", "statistics", "string", "typing",
}

FORBIDDEN_BUILTINS = {"open", "eval", "exec", "compile", "__import__", "input", "breakpoint"}

CODE_FENCE_RE = re.compile(r"```(?:python|py)?\s*\n(.*?)```", re.S | re.I)


class ExtractionError(ValueError):
    pass


def _prompt_imports(prompt: str) -> list[ast.stmt]:
    tree = ast.parse(prompt)
    return [n for n in tree.body if isinstance(n, (ast.Import, ast.ImportFrom))]


def _is_main_guard(node: ast.stmt) -> bool:
    if not isinstance(node, ast.If):
        return False
    src = ast.unparse(node.test)
    return "__name__" in src and "__main__" in src


def extract_code(raw_text: str, entry_point: str, prompt: str = "") -> str:
    """Extract runnable module code, stripping markdown, prints, asserts, and __main__ blocks."""
    text = (raw_text or "").strip()
    if not text:
        raise ExtractionError("empty model response")

    blocks = [b.strip() for b in CODE_FENCE_RE.findall(text) if b.strip()]
    if blocks:
        with_entry = [b for b in blocks if re.search(rf"\bdef\s+{re.escape(entry_point)}\s*\(", b)]
        candidate = with_entry[-1] if with_entry else max(blocks, key=len)
    else:
        candidate = text

    # Fallback: if model returned only the indented body without def header, prepend prompt signature
    if not re.search(rf"\bdef\s+{re.escape(entry_point)}\s*\(", candidate) and prompt:
        candidate = prompt + "\n" + candidate

    try:
        tree = ast.parse(candidate)
    except SyntaxError as exc:
        raise ExtractionError(f"syntax error: {exc.msg} (line {exc.lineno})") from exc

    cleaned = []
    seen_imports = set()
    for node in tree.body:
        if isinstance(node, (ast.Expr, ast.Assert)):
            continue
        if _is_main_guard(node):
            continue
        if isinstance(node, (ast.Import, ast.ImportFrom)):
            seen_imports.add(ast.unparse(node))
        cleaned.append(node)

    # Prepend any prompt-level imports omitted by the model
    if prompt:
        extra_imports = []
        for imp in _prompt_imports(prompt):
            imp_src = ast.unparse(imp)
            if imp_src not in seen_imports:
                extra_imports.append(imp)
                seen_imports.add(imp_src)
        cleaned = extra_imports + cleaned

    tree.body = cleaned
    defs = {n.name for n in tree.body if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef))}
    if entry_point not in defs:
        raise ExtractionError(f"entry_point '{entry_point}' not found at module level")

    ast.fix_missing_locations(tree)
    return ast.unparse(tree)


def validate_safe_ast(source: str, entry_point: str) -> ast.Module:
    tree = ast.parse(source)
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                root_mod = alias.name.split(".")[0]
                if root_mod not in ALLOWED_IMPORTS:
                    raise ExtractionError(f"disallowed import: {root_mod}")
        elif isinstance(node, ast.ImportFrom):
            root_mod = (node.module or "").split(".")[0]
            if root_mod not in ALLOWED_IMPORTS:
                raise ExtractionError(f"disallowed import-from: {root_mod}")
        elif isinstance(node, ast.Name) and node.id in FORBIDDEN_BUILTINS:
            raise ExtractionError(f"disallowed builtin: {node.id}")
        elif isinstance(node, ast.Attribute) and node.attr.startswith("__") and node.attr.endswith("__"):
            if node.attr not in {"__init__", "__len__", "__lt__", "__eq__", "__repr__"}:
                raise ExtractionError(f"disallowed dunder attribute: {node.attr}")
    defs = {n.name for n in tree.body if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef))}
    if entry_point not in defs:
        raise ExtractionError(f"missing entry_point: {entry_point}")
    return tree


def _equal(actual, expected, atol: float) -> bool:
    if isinstance(expected, bool):
        return isinstance(actual, bool) and actual == expected
    if isinstance(expected, int):
        # A floating tolerance can silently accept off-by-one large integers.
        return isinstance(actual, (int, float)) and not isinstance(actual, bool) and actual == expected
    if isinstance(expected, float):
        return (
            isinstance(actual, (int, float))
            and not isinstance(actual, bool)
            and math.isfinite(actual)
            and math.isclose(actual, expected, rel_tol=1e-9, abs_tol=max(atol, 1e-9))
        )
    if isinstance(expected, list):
        return isinstance(actual, list) and len(actual) == len(expected) and all(
            _equal(a, b, atol) for a, b in zip(actual, expected)
        )
    if isinstance(expected, dict):
        return isinstance(actual, dict) and actual.keys() == expected.keys() and all(
            _equal(actual[k], v, atol) for k, v in expected.items()
        )
    return type(actual) is type(expected) and actual == expected


def _run_child(payload: dict) -> dict:
    import copy
    source = payload["source"]
    entry = payload["entry_point"]
    inputs = payload["inputs"]
    validate_safe_ast(source, entry)
    ns: dict = {}
    exec(compile(source, "<candidate>", "exec"), ns)
    fn = ns[entry]
    results = []
    for args in inputs:
        try:
            val = fn(*copy.deepcopy(args))
            encoded = json.dumps(val, allow_nan=False)
            results.append({"ok": True, "value": json.loads(encoded)})
        except Exception as exc:
            results.append({"ok": False, "error_type": type(exc).__name__, "error": str(exc)[:160]})
    return {"status": "OK", "values": results}


def execute_code(source: str, entry_point: str, inputs: list, timeout: int = 5) -> dict:
    if os.name != "posix":
        raise RuntimeError("isolated subprocess execution requires POSIX")
    try:
        validate_safe_ast(source, entry_point)
    except (SyntaxError, ExtractionError) as exc:
        return {"status": "REJECTED", "error": str(exc)[:240]}

    payload = json.dumps({"source": source, "entry_point": entry_point, "inputs": inputs}, allow_nan=False)
    try:
        proc = subprocess.run(
            [sys.executable, "-I", str(Path(__file__).resolve()), "--child"],
            input=payload,
            text=True,
            capture_output=True,
            timeout=timeout,
            env={"PATH": "/usr/bin:/bin", "PYTHONHASHSEED": "0"},
            cwd="/",
            start_new_session=True,
        )
        if proc.returncode != 0:
            err = (proc.stderr or proc.stdout or "").strip()[:240]
            return {"status": "ERROR", "error": f"child exit {proc.returncode}: {err}"}
        return json.loads(proc.stdout)
    except subprocess.TimeoutExpired:
        return {"status": "TIMEOUT", "error": f"exceeded {timeout}s timeout"}
    except Exception as exc:
        return {"status": "ERROR", "error": str(exc)[:240]}


def grade_solution(raw_text: str, task: dict, split_key: str = "weak") -> dict:
    """Extract, execute, and grade candidate code on task['weak'] or task['strong']."""
    try:
        source = extract_code(raw_text, task["entry_point"], task["prompt"])
    except ExtractionError as exc:
        return {
            "pass": False,
            "status": "EXTRACTION_ERROR",
            "error": str(exc),
            "source": "",
            "passed_tests": 0,
            "total_tests": len(task[split_key]),
            "first_failure": {"kind": "extraction", "message": str(exc)},
        }

    tests = task[split_key]
    res = execute_code(source, task["entry_point"], [t["args"] for t in tests], timeout=6)
    if res["status"] != "OK":
        return {
            "pass": False,
            "status": res["status"],
            "error": res.get("error", ""),
            "source": source,
            "passed_tests": 0,
            "total_tests": len(tests),
            "first_failure": {"kind": res["status"].lower(), "message": res.get("error", "")},
        }

    values = res["values"]
    atol = float(task.get("atol", 1e-9))
    passed_count = 0
    first_failure = None
    for idx, (out, test) in enumerate(zip(values, tests)):
        if out["ok"] and _equal(out["value"], test["expected"], atol):
            passed_count += 1
        elif first_failure is None:
            if not out["ok"]:
                first_failure = {
                    "kind": "runtime_error",
                    "case_index": idx,
                    "args": repr(test["args"])[:180],
                    "expected": repr(test["expected"])[:140],
                    "error_type": out["error_type"],
                    "message": out.get("error", ""),
                }
            else:
                first_failure = {
                    "kind": "wrong_answer",
                    "case_index": idx,
                    "args": repr(test["args"])[:180],
                    "expected": repr(test["expected"])[:140],
                    "actual": repr(out["value"])[:140],
                }

    return {
        "pass": passed_count == len(tests),
        "status": "OK" if passed_count == len(tests) else ("RUNTIME_FAIL" if first_failure and first_failure["kind"] == "runtime_error" else "WRONG_ANSWER"),
        "source": source,
        "passed_tests": passed_count,
        "total_tests": len(tests),
        "first_failure": first_failure,
    }


if __name__ == "__main__":
    if "--child" in sys.argv:
        resource.setrlimit(resource.RLIMIT_CPU, (4, 4))
        resource.setrlimit(resource.RLIMIT_AS, (768 * 1024 * 1024, 768 * 1024 * 1024))
        resource.setrlimit(resource.RLIMIT_FSIZE, (0, 0))
        resource.setrlimit(resource.RLIMIT_NOFILE, (32, 32))
        resource.setrlimit(resource.RLIMIT_CORE, (0, 0))
        try:
            data = json.loads(sys.stdin.read(4_000_000))
            sys.stdout.write(json.dumps(_run_child(data), allow_nan=False))
        except Exception as exc:
            sys.stdout.write(json.dumps({"status": "ERROR", "error": f"{type(exc).__name__}: {exc}"}))
