"""One bounded TEST_DOUBLE check of frozen editor feedback and dispatch budgets.

Only hash-checked function/class bodies run, with closed dependency shims. No
provider, upstream plugin discovery, task data or model-generated edit runs.
This is a compatibility projection, not a production sandbox or model runner.
"""
import argparse
import ast
import builtins
import hashlib
import json
import os
from pathlib import Path
import re
import subprocess
import sys
import tempfile
import time
from types import SimpleNamespace
from typing import Any, Dict, List, Optional

ROOT = Path(__file__).resolve().parents[1]
CACHE = ROOT / "manifests/rsi-source-reuse-v1"


def digest(raw):
    return hashlib.sha256(raw).hexdigest()


def encoded(value):
    return json.dumps(value, sort_keys=True, ensure_ascii=False, separators=(",", ":")).encode()


class BudgetStop(RuntimeError):
    pass


class DispatchBudget:
    """Reserve before each fake backend dispatch; failures never refund it."""
    def __init__(self, calls=3, input_bytes=60_000, output_bytes=16_000, seconds=3):
        self.limits = calls, input_bytes, output_bytes
        self.deadline = time.monotonic() + seconds
        self.calls = self.attempts = self.input_bytes = self.output_bytes = 0

    def invoke(self, payload, action):
        self.attempts += 1
        size = len(encoded(payload))
        if time.monotonic() >= self.deadline or self.calls >= self.limits[0] or self.input_bytes + size > self.limits[1]:
            raise BudgetStop("Dispatch refused before backend entry")
        self.calls += 1
        self.input_bytes += size
        result = action()
        self.output_bytes += len(result.encode())
        if self.output_bytes > self.limits[2]:
            raise BudgetStop("Stub output byte limit exceeded")
        return result


def feedback_packet(rows):
    """Dev observations only: no answers, hidden tests or arbitrary extra keys."""
    seen, groups = set(), {}
    for row in rows:
        if set(row) != {"task_id", "category", "passed", "error"} or type(row["passed"]) is not bool:
            raise ValueError("Feedback fields/types mismatch")
        if not all(isinstance(row[k], str) and row[k] for k in ("task_id", "category")) or not isinstance(row["error"], str):
            raise ValueError("Invalid public feedback record")
        if row["task_id"] in seen or (row["passed"] and row["error"]):
            raise ValueError("Duplicate/inconsistent feedback")
        seen.add(row["task_id"])
        groups.setdefault(row["category"], []).append(row["passed"])
    if not rows:
        raise ValueError("Empty feedback cannot imply a zero success rate")
    return {"tasks": rows, "success_rate": sum(r["passed"] for r in rows) / len(rows),
            "errors": [r["error"] for r in rows if r["error"]],
            "by_category": {k: sum(v) / len(v) for k, v in sorted(groups.items())}}


def public_evidence(rows, history_rows):
    # All roles can obtain the same raw history used by the automatic helper.
    return {"current": feedback_packet(rows), "history_oldest_first": [feedback_packet(r) for r in history_rows]}


class FixtureFiles:
    """Expose read-only feedback operations, never the host's filesystem."""
    def __init__(self, root):
        self.root = root.resolve()
        self.os = SimpleNamespace(path=SimpleNamespace(
            exists=lambda p: self.path(p).exists(), isdir=lambda p: self.path(p).is_dir(),
            isfile=lambda p: self.path(p).is_file(), getmtime=lambda p: self.path(p).stat().st_mtime,
            join=os.path.join), listdir=lambda p: os.listdir(self.path(p)), walk=lambda p: os.walk(self.path(p)))

    def path(self, value):
        path = Path(value).resolve()
        if not path.is_relative_to(self.root):
            raise ValueError("Feedback path outside fixture")
        return path

    def open(self, value, mode="r", *args, **kwargs):
        if mode not in ("r", "rb"):
            raise ValueError("Feedback is read-only")
        return self.path(value).open(mode, *args, **kwargs)


def projected_definitions(raw, filename, namespace):
    """Keep audited bodies unchanged; replace imports and omit the main demo."""
    module = ast.parse(raw, filename)
    kept = []
    for node in module.body:
        if isinstance(node, (ast.Import, ast.ImportFrom)):
            continue
        if isinstance(node, ast.If) and ast.unparse(node.test) == "__name__ == '__main__'":
            continue
        if isinstance(node, ast.Expr) and isinstance(node.value, ast.Constant) and isinstance(node.value.value, str):
            continue
        if not isinstance(node, (ast.FunctionDef, ast.ClassDef)) or node.decorator_list:
            raise ValueError("Unaudited top-level execution refused")
        kept.append(node)
    for node in ast.walk(ast.Module(body=kept, type_ignores=[])):
        if isinstance(node, ast.Attribute) and node.attr.startswith("__"):
            raise ValueError("Dunder access refused in projection")
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and node.func.id in {"eval", "exec", "compile", "__import__", "globals", "locals", "getattr", "setattr"}:
            raise ValueError("Dynamic execution refused in projection")
    allowed = {name: getattr(builtins, name) for name in (
        "__build_class__", "object", "Exception", "str", "int", "float", "bool", "dict", "list",
        "len", "any", "isinstance", "enumerate", "sorted", "reversed", "repr")}
    allowed.update(print=lambda *a, **k: None, open=namespace["open"])
    namespace.update(__builtins__=allowed, __name__="frozen_compatibility_projection")
    exec(compile(ast.Module(body=kept, type_ignores=[]), filename, "exec"), namespace)
    return namespace


def compatibility_loader(original, files):
    """The only feedback revision: a canonical directory view becomes flat."""
    def load(path):
        location = files.path(path)
        packet = location / "evaluation.json" if location.is_dir() else location
        if packet.name == "evaluation.json" and packet.is_file():
            with files.open(packet) as stream:
                value = json.load(stream)
            if value != feedback_packet(value["tasks"]):
                raise ValueError("Derived feedback metrics disagree with observations")
            return value
        return original(path)
    return load


def pinned_sources(cache):
    report = json.loads((ROOT / "evidence/DRSI-SOURCE-REUSE-v1/source_report.json").read_text())
    paths = {
        "chat": (cache / "assets/b9af3daea510ac547bed843ef155ff8ba6b893777c548b2b8fab533c5209f98f", "b9af3daea510ac547bed843ef155ff8ba6b893777c548b2b8fab533c5209f98f"),
        "informed": (ROOT / "templates/rsi_reuse_informed_meta_agent.py", report["informed_reference"]["sha256"]),
    }
    for editor in report["editors"]:
        ident = editor["id"]
        paths[ident] = cache / "editors" / ident / "meta_agent.py", editor["meta_agent"]["sha256"]
        if ident == "hyp2_gen1":
            paths["helper"] = cache / "editors" / ident / "utils/eval_analysis.py", editor["files"]["utils/eval_analysis.py"]["sha256"]
    result = {}
    for key, (path, expected) in paths.items():
        raw = path.read_bytes()
        if key == "informed":
            raw = raw.replace(b"\r\n", b"\n")
        if digest(raw) != expected:
            raise ValueError("Pinned source changed: " + key)
        result[key] = raw
    return result


def worker(cache):
    cache = cache.resolve()
    if not cache.is_relative_to((ROOT / "manifests").resolve()):
        raise ValueError("Use the ignored source-preparation cache")
    source = pinned_sources(cache)
    with tempfile.TemporaryDirectory(prefix="bounded-compat-", dir=cache) as directory:
        root = Path(directory).resolve()
        if not root.is_relative_to(cache):
            raise ValueError("Temporary compatibility workspace escaped cache")
        public = root / "feedback"
        public.mkdir()
        rows = [{"task_id": "SYN-0", "category": "python", "passed": True, "error": ""},
                {"task_id": "SYN-1", "category": "python", "passed": False, "error": "synthetic timeout"},
                {"task_id": "SYN-2", "category": "go", "passed": True, "error": ""}]
        evidence = public_evidence(rows, [rows[:1], rows])
        packet = evidence["current"]
        (public / "evaluation.json").write_bytes(encoded(packet))
        for number, history_packet in enumerate(evidence["history_oldest_first"]):
            folder = public / f"iteration_{number}"
            folder.mkdir()
            (folder / "evaluation.json").write_bytes(encoded(history_packet))
            os.utime(folder, (1_650_000_000 + number, 1_650_000_000 + number))
        files = FixtureFiles(public)
        base_namespace = dict(os=files.os, json=json, re=re, Path=files.path,
                              Any=Any, Dict=Dict, List=List, Optional=Optional, open=files.open)
        helper = projected_definitions(source["helper"], "pinned_eval_analysis.py", dict(base_namespace))
        raw_directory = helper["analyze_performance"](helper["load_evaluation_results"](str(public)))
        raw_file = helper["analyze_performance"](helper["load_evaluation_results"](str(public / "evaluation.json")))
        if raw_directory["total_tasks"] != 0 or raw_directory["success_rate"] != 0 or raw_file["total_tasks"] != 3:
            raise RuntimeError("Raw helper diagnostic changed; stop rather than retune")
        helper["load_evaluation_results"] = compatibility_loader(helper["load_evaluation_results"], files)
        adapted = helper["analyze_performance"](helper["load_evaluation_results"](str(public)))
        if adapted["total_tasks"] != 3 or adapted["success_rate"] != 2 / 3:
            raise RuntimeError("Single feedback revision failed")
        scenarios = []
        for ident in ("informed", "hyp1_gen1", "hyp2_gen1"):
            for mode in ("edit_roundtrip", "truncation_retry"):
                target = root / (ident + "_" + mode)
                target.mkdir()
                original = b"# Synthetic common target, never executed.\n"
                (target / "agent.py").write_bytes(original)
                budget = DispatchBudget()
                trace, logs, requested = [], [], []

                def read_feedback():
                    trace.append({"tool": "read_feedback", "packet_sha256": digest(encoded(evidence)), "history_packets": len(evidence["history_oldest_first"])})
                    return encoded(evidence).decode()

                def edit_target(path, append):
                    if path != "agent.py" or append != "\n# OFFLINE_COMPATIBILITY_PROBE\n":
                        raise ValueError("Only the declared fixture edit is available")
                    file = target / "agent.py"
                    file.write_bytes(file.read_bytes() + append.encode())
                    trace.append({"tool": "edit_target"})
                    return "fixture edit recorded"

                def load_tools(**_):
                    return [{"info": {"name": name, "description": "Offline fixture tool", "input_schema": {}}, "function": fn}
                            for name, fn in (("read_feedback", read_feedback), ("edit_target", edit_target))]

                def backend(msg, model, msg_history):
                    history = list(msg_history)
                    def response():
                        if mode == "truncation_retry":
                            return '<json>{"tool_name":"edit_target","tool_input":' + "x" * 2100
                        if budget.calls == 1:
                            return '<json>{"tool_name":"read_feedback","tool_input":{}}</json>'
                        if budget.calls == 2:
                            return '<json>' + json.dumps({"tool_name": "edit_target", "tool_input": {"path": "agent.py", "append": "\n# OFFLINE_COMPATIBILITY_PROBE\n"}}) + '</json>'
                        return "Offline fixture complete."
                    reply = budget.invoke({"msg": msg, "model": model, "history": history}, response)
                    history.extend([{"role": "user", "content": msg}, {"role": "assistant", "content": reply}])
                    return reply, history, {"mode": "TEST_DOUBLE"}

                native = projected_definitions(source["chat"], "pinned_llm_withtools.py",
                                               dict(base_namespace, get_response_from_llm=backend, load_tools=load_tools))
                def bounded_chat(*args, **kwargs):
                    requested.append(kwargs.get("max_tool_calls", 40))
                    return native["chat_with_agent"](*args, **kwargs)
                agent = projected_definitions(source[ident], "pinned_" + ident + ".py",
                    dict(base_namespace, AgentSystem=type("OfflineBase", (), {}), chat_with_agent=bounded_chat,
                         generate_improvement_report=helper["generate_improvement_report"],
                         get_previous_iterations_summary=helper["get_previous_iterations_summary"]))["MetaAgent"]()
                agent.model, agent.log = "OFFLINE_PROTOCOL_STUB", logs.append
                stopped = False
                try:
                    agent.forward(str(target), str(public), iterations_left=2)
                except BudgetStop:
                    stopped = True
                changed = (target / "agent.py").read_bytes() != original
                expected = mode == "edit_roundtrip"
                if budget.calls != 3 or changed != expected or stopped == expected:
                    raise RuntimeError("Compatibility or enforced dispatch bound failed")
                if expected and [r["tool"] for r in trace] != ["read_feedback", "edit_target"]:
                    raise RuntimeError("Common tool/feedback roundtrip failed")
                if not expected and (budget.attempts != 4 or trace):
                    raise RuntimeError("Retry was not bounded before backend entry")
                if ident == "hyp2_gen1" and not any("Total Tasks: 3" in log and "66.67%" in log for log in logs):
                    raise RuntimeError("Candidate did not receive the corrected summary")
                scenarios.append({"editor": ident, "scenario": mode, "requested_native_tool_caps": requested,
                    "common_backend_call_cap": 3, "stub_backend_calls": budget.calls, "dispatch_attempts": budget.attempts,
                    "budget_stop_observed": stopped, "target_changed": changed, "tool_events": trace,
                    "feedback_sha256": digest(encoded(evidence)), "initial_target_sha256": digest(original),
                    "real_model_calls": 0, "control_passed": True})
        return {"date": "2026-12-06", "mode": "TEST_DOUBLE_COMPATIBILITY_ONLY", "status": "PASS_BOUNDED_PROJECTION",
            "material_compatibility_revisions": 1, "sources_sha256": {k: digest(v) for k, v in source.items()},
            "feedback_diagnostic": {"fixture_tasks": 3, "fixture_success_rate": 2 / 3,
                "raw_directory_total_tasks": raw_directory["total_tasks"], "raw_directory_success_rate": raw_directory["success_rate"],
                "raw_file_total_tasks": raw_file["total_tasks"], "adapted_directory_total_tasks": adapted["total_tasks"],
                "adapted_directory_success_rate": adapted["success_rate"], "history_packets_available_to_all_roles": len(evidence["history_oldest_first"]),
                "scope": "Synthetic directory input only; not a diagnosis of authors' reported experiments"},
            "scenarios": scenarios, "stub_backend_calls": sum(r["stub_backend_calls"] for r in scenarios),
            "real_model_calls": 0, "external_network_requests": 0, "ssh_connections": 0,
            "source_files_modified": False, "upstream_plugins_loaded": False, "benchmark_data_loaded": False,
            "benchmark_score_produced": False, "real_execution_ready": False,
            "limits": "Imports/API/tools replaced by closed fixture shims. Call/byte caps are test units, not real tokenizer or provider retry enforcement. Full runtime and scientific admission remain unresolved."}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache", type=Path, default=CACHE)
    parser.add_argument("--worker", action="store_true", help=argparse.SUPPRESS)
    args = parser.parse_args()
    if args.worker:
        print(json.dumps(worker(args.cache), indent=2))
        return
    keep = ("PATH", "SYSTEMROOT", "SYSTEMDRIVE", "TEMP", "TMP", "WINDIR", "COMSPEC")
    env = {k: v for k, v in os.environ.items() if k.upper() in keep}
    child = subprocess.run([sys.executable, "-I", "-B", str(Path(__file__).resolve()), "--worker", "--cache", str(args.cache.resolve())],
                           env=env, capture_output=True, text=True, timeout=15)
    if child.returncode:
        raise RuntimeError("Compatibility check failed; no automatic repair/retry:\n" + child.stderr[-3000:])
    report = json.loads(child.stdout)
    (args.cache / "compatibility_report.json").write_bytes(json.dumps(report, indent=2).encode() + b"\n")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
