"""Standalone resource-capped child runner for MBPP+ weak & strong grading (with actual-value diagnostics)."""
import ast
import contextlib
import io
import json
import resource
import sys


def _try_actual_for_assert(stmt: str, ns: dict) -> str:
    """If stmt is `assert lhs == rhs`, safely evaluate lhs to show actual vs expected."""
    try:
        node = ast.parse(stmt).body[0]
        if isinstance(node, ast.Assert) and isinstance(node.test, ast.Compare) and len(node.test.comparators) == 1:
            lhs_src = ast.unparse(node.test.left)
            rhs_src = ast.unparse(node.test.comparators[0])
            actual = eval(compile(lhs_src, "<lhs>", "eval"), ns)
            expected = eval(compile(rhs_src, "<rhs>", "eval"), ns)
            return f"actual={repr(actual)[:120]}, expected={repr(expected)[:120]}"
    except Exception:
        pass
    return ""


def run_child(payload: dict) -> dict:
    source = payload["source"]
    mode = payload["mode"]
    ns: dict = {}
    sink = io.StringIO()
    with contextlib.redirect_stdout(sink):
        exec(compile(source, "<candidate>", "exec"), ns)

        if mode == "weak":
            for imp in payload.get("test_imports") or []:
                if imp.strip():
                    exec(compile(imp, "<imp>", "exec"), ns)
            tests = payload["test_list"]
            passed = 0
            first_fail = None
            for idx, stmt in enumerate(tests):
                try:
                    exec(compile(stmt, f"<weak_{idx}>", "exec"), ns)
                    passed += 1
                except AssertionError as exc:
                    if first_fail is None:
                        diag = _try_actual_for_assert(stmt, ns)
                        msg = str(exc)[:120] or diag
                        first_fail = {"kind": "wrong_answer", "case_index": idx, "test": stmt[:220], "message": msg}
                except Exception as exc:
                    if first_fail is None:
                        first_fail = {"kind": "runtime_error", "case_index": idx, "test": stmt[:220], "error_type": type(exc).__name__, "message": str(exc)[:160]}
            return {
                "status": "OK",
                "pass": passed == len(tests),
                "passed_tests": passed,
                "total_tests": len(tests),
                "first_failure": first_fail,
            }
        else:
            try:
                exec(compile(payload["test_script"], "<strong_test>", "exec"), ns)
                return {"status": "OK", "pass": True, "first_failure": None}
            except AssertionError as exc:
                return {"status": "OK", "pass": False, "first_failure": {"kind": "wrong_answer", "message": str(exc)[:220]}}
            except Exception as exc:
                return {"status": "OK", "pass": False, "first_failure": {"kind": "runtime_error", "error_type": type(exc).__name__, "message": str(exc)[:220]}}


if __name__ == "__main__":
    resource.setrlimit(resource.RLIMIT_CPU, (12, 12))
    resource.setrlimit(resource.RLIMIT_FSIZE, (0, 0))
    resource.setrlimit(resource.RLIMIT_CORE, (0, 0))
    try:
        payload = json.loads(sys.stdin.read())
        sys.stdout.write(json.dumps(run_child(payload)))
    except Exception as exc:
        sys.stdout.write(json.dumps({"status": "ERROR", "pass": False, "error": f"{type(exc).__name__}: {exc}"}))

