"""Audit one completed pilot and regrade its fixed outputs; no model loading."""
import hashlib
import json
from pathlib import Path
import sys


def records(path):
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line]


def main():
    root = Path(__file__).resolve().parent.parent
    sys.path.insert(0, str(root / "src"))
    from experience_playbook.dataset import prepare_tasks
    from experience_playbook.experiment import summarize_stage2
    from experience_playbook.sandbox import grade_solution
    cfg = json.loads((root / "configs/playbook-pilot-v1.json").read_text())
    run = Path(cfg["run_dir"])
    state = json.loads((run / "status.json").read_text())
    assert state["status"] == "COMPLETED", state
    epdir = run / "episodes"
    summary = json.loads((epdir / "summary.json").read_text())
    manifest = json.loads((epdir / "manifest.json").read_text())
    calls = records(epdir / "calls.jsonl")
    requests = records(epdir / "requests.jsonl")
    starts = {r["request_id"]: r for r in requests if r["status"] == "STARTED"}
    ends = {r["request_id"]: r for r in requests if r["status"] == "COMPLETED"}
    assert len(starts) == len(ends) == len(calls) <= cfg["max_calls"]
    assert len(requests) == 2 * len(calls) and not any(r["status"] == "ERROR" for r in requests)
    assert [c["request_id"] for c in calls] == list(range(1, len(calls) + 1))
    assert not summary["is_mock"] and manifest["origin"] == "REAL_MODEL"
    assert manifest["config"]["model_path"] == cfg["model_path"]
    assert manifest["splits"] == cfg["splits"] and manifest["data_identity"] == cfg["data_identity"]
    for call in calls:
        rid = call["request_id"]
        assert call["origin"] == "REAL_MODEL" and call["messages"] == starts[rid]["messages"]
        assert call["output_tokens"] == ends[rid]["output_tokens"] <= starts[rid]["options"]["max_new_tokens"]
        assert call["input_tokens"] == ends[rid]["input_tokens"]
    assert sum(c["output_tokens"] for c in calls) <= cfg["max_output_tokens"]
    assert summary["whole_run_cost"]["calls"] == len(calls)
    assert summary["whole_run_cost"]["input_tokens"] == sum(c["input_tokens"] for c in calls)
    assert summary["whole_run_cost"]["output_tokens"] == sum(c["output_tokens"] for c in calls)
    acquisition = records(epdir / "stage1_episodes.jsonl")
    episodes = records(epdir / "stage2_episodes.jsonl")
    assert len(acquisition) == 10 and {e["task_id"] for e in acquisition} == set(cfg["splits"]["stage1"])
    assert len(episodes) == 45 and set(cfg["splits"]["stage1"]).isdisjoint(cfg["splits"]["stage2"])
    grouped = {arm: [e for e in episodes if e["arm"] == arm] for arm in cfg["arms"]}
    assert all(len(rows) == 15 and {e["task_id"] for e in rows} == set(cfg["splits"]["stage2"])
               for rows in grouped.values())
    for key, value in summarize_stage2(grouped).items():
        assert summary[key] == value, key
    data = prepare_tasks(stage1_size=10, stage2_size=15)
    count = 0
    outcomes = []
    for e in episodes:
        task = data["tasks"][e["task_id"]]
        for index, expected in [(0, e["strong_turn0_pass"]), (-1, e["strong_final_pass"])]:
            assert grade_solution(e["turns"][index]["raw"], task, "strong")["pass"] == expected
            count += 1
        outcomes.append({k: e[k] for k in ("task_id", "arm", "turns_used", "weak_turn0_pass",
                        "weak_final_pass", "strong_turn0_pass", "strong_final_pass",
                        "total_input_tokens", "total_output_tokens", "total_latency_ms")})
        outcomes[-1]["weak_statuses"] = [t["weak"]["status"] for t in e["turns"]]
        outcomes[-1]["strong_status"] = e["strong_final"]["status"]
    verification = {
        "status": "PASS", "real_model_calls": len(calls), "paired_episodes": len(episodes),
        "same_grader_cpu_rechecks": count, "independent_review": False,
        "meaning": "Request/output chain, fixed split, cost and recomputed summaries agree; "
                   "90 rechecks use the same frozen grader, not an independent assessment.",
        "config_sha256": hashlib.sha256((root / "configs/playbook-pilot-v1.json").read_bytes()).hexdigest(),
        "files_sha256": {p.name: hashlib.sha256(p.read_bytes()).hexdigest()
                         for p in sorted(epdir.iterdir()) if p.is_file()},
    }
    (run / "verification.json").write_text(json.dumps(verification, indent=2) + "\n")
    (run / "paired_outcomes.json").write_text(json.dumps(outcomes, indent=2) + "\n")
    print(json.dumps(verification))


if __name__ == "__main__":
    main()
