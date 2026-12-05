"""Exercise pinned public harness code with a loopback TEST_DOUBLE, never an LLM.

This checks an edit/observation/finish exchange and an expired-deadline negative
control. It loads no benchmark cases, hidden grader, solution or credentials.
"""
import argparse
import hashlib
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import threading
import time

from prepare_rsi_reuse import ROOT, SPEC


def run_smoke(cache):
    cache = cache.resolve()
    if not cache.is_relative_to((ROOT / "manifests").resolve()):
        raise ValueError("Use the ignored source-preparation cache")
    spec = json.loads(SPEC.read_text(encoding="utf-8"))
    harness = cache / "external-development-task/environment/baseline/harness"
    checked_source = {}
    for item in spec["assets"]:
        if item.get("kind") == "scale" and item["path"].endswith(".py"):
            raw = (harness / Path(item["path"]).name).read_bytes()
            if hashlib.sha256(raw).hexdigest() != item["sha256"]:
                raise ValueError("Official source changed; execution refused")
            checked_source[Path(item["path"]).name] = raw
    if set(checked_source) != {"agent.py", "llm.py", "run.py", "tools.py"}:
        raise ValueError("Expected exactly the four audited public harness files")
    requests, errors = [], []

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *_):
            pass

        def do_POST(self):
            length = int(self.headers.get("Content-Length", "0"))
            if self.path != "/chat/completions" or not 0 < length <= 100_000:
                self.send_error(400)
                return
            body = json.loads(self.rfile.read(length))
            requests.append(body)
            if body.get("model") != "OFFLINE_PROTOCOL_STUB" or len(requests) > 2:
                errors.append("Unexpected model or extra request")
                self.send_error(400)
                return
            if len(requests) == 1:
                message = {"role": "assistant", "content": "", "tool_calls": [{
                    "id": "offline-edit-1", "type": "function", "function": {
                        "name": "edit", "arguments": json.dumps({"command": "create", "path": "probe_result.py", "file_text": "value = 7\n"})}}]}
            else:
                messages = body.get("messages", [])
                if not messages or messages[-1].get("tool_call_id") != "offline-edit-1" or messages[-1].get("content") != "created probe_result.py":
                    errors.append("Tool observation was not returned with the matching call id")
                message = {"role": "assistant", "content": "Offline fixture complete."}
            response = json.dumps({"choices": [{"message": message}]}).encode()
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(response)))
            self.end_headers()
            self.wfile.write(response)

    server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    server.daemon_threads = True
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    records = []
    try:
        # Each task workspace is a new owned child of the ignored cache. Source
        # and frozen archives stay untouched; generated fixture output is local.
        with tempfile.TemporaryDirectory(prefix="offline-contract-", dir=cache) as directory:
            work = Path(directory).resolve()
            if not work.is_relative_to(cache):
                raise ValueError("Temporary fixture escaped cache")
            isolated_source = work / "harness"
            isolated_source.mkdir()
            for name, raw in checked_source.items():
                (isolated_source / name).write_bytes(raw)
            for scenario, delta, expected_artifact in [("edit_observe_finish", 60, True), ("expired_deadline", None, False)]:
                task = work / scenario
                (task / ".docs").mkdir(parents=True)
                (task / ".docs/instructions.md").write_text("Synthetic protocol fixture: create probe_result.py with value = 7.\n", encoding="utf-8")
                # Exclude inherited API keys, account tokens and model endpoints.
                keep = ("PATH", "SYSTEMROOT", "SYSTEMDRIVE", "TEMP", "TMP", "WINDIR", "COMSPEC")
                env = {k: v for k, v in os.environ.items() if k.upper() in keep}
                env.update(MODEL_BASE_URL=f"http://127.0.0.1:{server.server_port}", MODEL_NAME="OFFLINE_PROTOCOL_STUB",
                           HARNESS_DEADLINE=str(time.time() + delta if delta is not None else 0))
                before = len(requests)
                child = subprocess.run([sys.executable, "-I", "-B", "-X", "utf8", str(isolated_source / "run.py"),
                                        "--workdir", str(task), "--language", "python"], env=env, cwd=task,
                                       capture_output=True, text=True, timeout=5)
                result = task / "probe_result.py"
                produced = result.exists() and result.read_bytes() in (b"value = 7\n", b"value = 7\r\n")
                calls = len(requests) - before
                expected_calls = 2 if expected_artifact else 0
                if child.returncode != 0 or child.stderr or errors or produced != expected_artifact or calls != expected_calls:
                    raise RuntimeError("Offline contract mismatch: " + scenario)
                records.append({"scenario": scenario, "child_exit_code": child.returncode, "expected_artifact": expected_artifact,
                                "artifact_observed": produced, "test_double_http_requests": calls,
                                "real_model_calls": 0, "expected_control_passed": True})
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=2)
    report = {"mode": "TEST_DOUBLE_PROTOCOL_ONLY", "status": "OFFLINE_CONTRACT_PASS", "source_spec_sha256": hashlib.sha256(SPEC.read_bytes().replace(b"\r\n", b"\n")).hexdigest(),
              "upstream_executed": "Pinned public baseline harness only, synthetic task and loopback stub; archived editors not executed",
              "scenarios": records, "real_model_calls": 0, "test_double_http_requests": len(requests),
              "external_network_requests": 0, "benchmark_data_loaded": False, "benchmark_score_produced": False,
              "important_boundary": "A zero exit code without an artifact is not a successful coding attempt; expired-deadline control intentionally produces no artifact",
              "official_submission_validated": False, "real_experiment_ready": False}
    (cache / "offline_contract_report.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache", type=Path, default=ROOT / "manifests/rsi-source-reuse-v1")
    print(json.dumps(run_smoke(parser.parse_args().cache), indent=2))


if __name__ == "__main__":
    main()
