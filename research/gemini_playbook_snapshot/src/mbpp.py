"""MBPP+ loader, deterministic train/eval split, and isolated subprocess weak/strong grader."""
import ast
import json
import os
import random
import resource
import subprocess
import sys
from pathlib import Path

from .sandbox import ExtractionError, extract_code

DEFAULT_MBPP_CACHE = Path("/root/rivermind-data/drsi_playbook_exp/cache/mbpp_plus_splits.json")


def _extract_entry_point(code: str, test_list: list[str]) -> str:
    tree = ast.parse(code)
    defs = [n.name for n in tree.body if isinstance(n, ast.FunctionDef)]
    if not defs:
        return ""
    joined_tests = "\n".join(test_list)
    for name in reversed(defs):
        if name in joined_tests:
            return name
    return defs[-1]


def _build_mbpp_prompt(row: dict, entry_point: str) -> str:
    examples = "\n".join(row["test_list"][:2])
    return (
        f"{row['prompt'].strip()}\n\n"
        f"Your function MUST be named `{entry_point}` and satisfy these example tests:\n"
        f"```python\n{examples}\n```"
    )


def _run_mbpp_child(payload: dict) -> dict:
    source = payload["source"]
    mode = payload["mode"]
    ns: dict = {}
    exec(compile(source, "<candidate>", "exec"), ns)

    if mode == "weak":
        imports = payload.get("test_imports") or []
        for imp in imports:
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
                    first_fail = {"kind": "wrong_answer", "case_index": idx, "test": stmt[:220], "message": str(exc)[:160]}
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
        test_script = payload["test_script"]
        try:
            exec(compile(test_script, "<strong_test>", "exec"), ns)
            return {"status": "OK", "pass": True, "first_failure": None}
        except AssertionError as exc:
            return {"status": "OK", "pass": False, "first_failure": {"kind": "wrong_answer", "message": str(exc)[:220]}}
        except Exception as exc:
            return {"status": "OK", "pass": False, "first_failure": {"kind": "runtime_error", "error_type": type(exc).__name__, "message": str(exc)[:220]}}


def _exec_mbpp_subprocess(payload: dict, timeout: int = 6) -> dict:
    try:
        proc = subprocess.run(
            [sys.executable, str(Path(__file__).resolve().with_name("_mbpp_child.py"))],
            input=json.dumps(payload),
            text=True,
            capture_output=True,
            timeout=timeout,
            env={"PATH": "/usr/bin:/bin", "PYTHONHASHSEED": "0", "OPENBLAS_NUM_THREADS": "1", "OMP_NUM_THREADS": "1", "MKL_NUM_THREADS": "1", "NUMEXPR_NUM_THREADS": "1"},
            cwd="/tmp",
            start_new_session=True,
        )
        if proc.returncode != 0:
            return {"status": "ERROR", "pass": False, "error": (proc.stderr or proc.stdout or "").strip()[:220]}
        return json.loads(proc.stdout)
    except subprocess.TimeoutExpired:
        return {"status": "TIMEOUT", "pass": False, "error": f"timeout>{timeout}s"}
    except Exception as exc:
        return {"status": "ERROR", "pass": False, "error": str(exc)[:220]}


def grade_mbpp(raw_text: str, task: dict, mode: str = "weak") -> dict:
    try:
        source = extract_code(raw_text, task["entry_point"], prompt="")
    except ExtractionError as exc:
        return {
            "pass": False,
            "status": "EXTRACTION_ERROR",
            "source": "",
            "passed_tests": 0,
            "total_tests": len(task["test_list"]) if mode == "weak" else 1,
            "first_failure": {"kind": "extraction", "message": str(exc)},
        }

    payload = {
        "source": source,
        "mode": mode,
        "test_imports": task.get("test_imports", []),
        "test_list": task["test_list"],
        "test_script": task["test_script"],
    }
    res = _exec_mbpp_subprocess(payload, timeout=6 if mode == "weak" else 8)
    if res.get("status") != "OK":
        return {
            "pass": False,
            "status": res.get("status", "ERROR"),
            "source": source,
            "passed_tests": 0,
            "total_tests": len(task["test_list"]) if mode == "weak" else 1,
            "first_failure": {"kind": res.get("status", "error").lower(), "message": res.get("error", "")},
        }
    return {
        "pass": bool(res["pass"]),
        "status": "OK" if res["pass"] else ("RUNTIME_FAIL" if (res.get("first_failure") or {}).get("kind") == "runtime_error" else "WRONG_ANSWER"),
        "source": source,
        "passed_tests": res.get("passed_tests", 1 if res["pass"] else 0),
        "total_tests": res.get("total_tests", 1),
        "first_failure": res.get("first_failure"),
    }


def prepare_mbpp_splits(
    cache_path: Path = DEFAULT_MBPP_CACHE,
    train_size: int = 120,
    eval_size: int = 120,
    seed: int = 20261206,
) -> dict:
    if cache_path.exists():
        cached = json.loads(cache_path.read_text(encoding="utf-8"))
        if cached.get("seed") == seed and len(cached["splits"]["train"]) == train_size and len(cached["splits"]["eval"]) == eval_size:
            return cached

    os.environ["HF_HOME"] = "/root/rivermind-data/developmental-rsi-eval/cache/huggingface"
    os.environ["HF_HUB_OFFLINE"] = "1"
    from datasets import load_dataset
    ds = load_dataset("evalplus/mbppplus", split="test")

    tasks = {}
    skipped = []
    for r in ds:
        tid = f"Mbpp/{r['task_id']}"
        try:
            entry = _extract_entry_point(r["code"], r["test_list"])
            if not entry:
                skipped.append((tid, "no entry_point"))
                continue
        except SyntaxError:
            skipped.append((tid, "canonical syntax error"))
            continue

        task = {
            "task_id": tid,
            "entry_point": entry,
            "prompt": _build_mbpp_prompt(r, entry),
            "raw_prompt": r["prompt"],
            "canonical_code": r["code"],
            "test_imports": list(r.get("test_imports") or []),
            "test_list": list(r["test_list"]),
            "test_script": r["test"],
        }
        g_w = grade_mbpp(r["code"], task, "weak")
        g_s = grade_mbpp(r["code"], task, "strong")
        if g_w["pass"] and g_s["pass"]:
            tasks[tid] = task
        else:
            skipped.append((tid, f"canonical fail weak={g_w['pass']} strong={g_s['pass']}"))

    ids = sorted(tasks.keys())
    rng = random.Random(seed)
    rng.shuffle(ids)
    assert train_size + eval_size <= len(ids), f"Only {len(ids)} verified MBPP+ tasks"
    data = {
        "seed": seed,
        "total_verified": len(tasks),
        "skipped_count": len(skipped),
        "splits": {
            "train": ids[:train_size],
            "eval": ids[train_size:train_size + eval_size],
        },
        "tasks": tasks,
    }
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    cache_path.write_text(json.dumps(data, ensure_ascii=False), encoding="utf-8")
    return data


if __name__ == "__main__":
    if "--child" in sys.argv:
        resource.setrlimit(resource.RLIMIT_CPU, (5, 5))
        resource.setrlimit(resource.RLIMIT_AS, (1536 * 1024 * 1024, 1536 * 1024 * 1024))
        resource.setrlimit(resource.RLIMIT_FSIZE, (0, 0))
        resource.setrlimit(resource.RLIMIT_CORE, (0, 0))
        try:
            payload = json.loads(sys.stdin.read())
            sys.stdout.write(json.dumps(_run_mbpp_child(payload)))
        except Exception as exc:
            sys.stdout.write(json.dumps({"status": "ERROR", "pass": False, "error": f"{type(exc).__name__}: {exc}"}))