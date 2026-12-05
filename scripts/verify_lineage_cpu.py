"""Verify public TEST_DOUBLE evidence and normalized CPU source fingerprints, no inference."""
import hashlib
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
FOLDER = ROOT / "evidence/DRSI-LINEAGE-PILOT-v1"


def digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, ensure_ascii=False,
                                    separators=(",", ":"), allow_nan=False).encode()).hexdigest()


def main():
    report = json.loads((FOLDER / "cpu_report.json").read_text(encoding="utf-8"))
    binding = json.loads((FOLDER / "cpu_binding.json").read_text(encoding="utf-8"))
    config = json.loads((ROOT / "configs/rsi-lineage-pilot-v1.json").read_text(encoding="utf-8"))
    assert report["data_kind"] == binding["mode"] == "TEST_DOUBLE"
    assert report["actual_model_calls"] == report["new_ssh_connections"] == 0
    assert report["test_double_dispatches"] == binding["dispatch_bound"]["max_calls"] == 372
    assert report["phase_dispatches"] == binding["dispatch_bound"]["phase_max_calls"]
    assert report["config_digest"] == digest(config)
    assert report["final_task_in_preseal_prompts"] is False
    assert report["private_canary_in_prompts"] is False
    assert report["all_cells_share_evidence"] and report["target_columns_equal"]
    cells = json.loads((FOLDER / "sealed_cells.json").read_text(encoding="utf-8"))
    assert len(cells) == 9
    assert {(c["editor"], c["target"], c["repeat"]) for c in cells} == {
        (i, j, 0) for i in range(3) for j in range(3)}
    assert len({c["evidence_hash"] for c in cells}) == 1
    for j in range(3):
        assert len({c["input_target_hash"] for c in cells if c["target"] == j}) == 1
    trace = json.loads((FOLDER / "cpu_trace.json").read_text(encoding="utf-8"))
    assert len(trace["dispatches"]) == 372
    events = {e["name"]: e for e in trace["events"]}
    assert events["ALL_EDITORS_FROZEN"]["calls_before_event"] == 120
    assert events["PROSPECTIVE_TARGETS_FROZEN"]["calls_before_event"] == 165
    assert events["ALL_EDIT_DECISIONS_SEALED"]["calls_before_event"] == 300
    assert events["PILOT_FINISHED"]["calls_before_event"] == 372
    assert events["ALL_EDIT_DECISIONS_SEALED"]["data"]["cells_hash"] == digest(cells)
    assert all(x["status"] == "OK" for x in trace["dispatches"])
    for name, expected in binding["sources"].items():
        path = (ROOT / name).resolve()
        assert path.is_relative_to(ROOT.resolve())
        assert hashlib.sha256(path.read_bytes().replace(b"\r\n", b"\n")).hexdigest() == expected, name
    for name, expected in report["public_file_sha256"].items():
        path = (FOLDER / name).resolve()
        assert path.is_relative_to(FOLDER.resolve())
        assert hashlib.sha256(path.read_bytes()).hexdigest() == expected
    print(json.dumps({"status": "CPU_EVIDENCE_PASS", "scope": "TEST_DOUBLE_ONLY",
                      "actual_model_calls": 0, "test_double_dispatches": 372,
                      "source_files_checked": len(binding["sources"])}))


if __name__ == "__main__":
    main()
