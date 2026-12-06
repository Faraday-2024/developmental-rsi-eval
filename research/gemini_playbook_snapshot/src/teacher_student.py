"""Cross-model Teacher (7B Playbook) -> Student (1.5B) transfer test on the exact same 60 Stage-2 tasks.

Separates reflection/distillation bottleneck from rule-execution/repair bottleneck:
  - teacher7b_all10: 1.5B student given all 10 clean rules distilled by 7B on Stage 1.
  - teacher7b_retrieved_top2: 1.5B student given relevance-gated top-2 rules from 7B's Stage-1 Playbook.
"""
import json
import time
from pathlib import Path

from .ablation_gated import retrieve_relevant_rules
from .backend import DEFAULT_MODEL_1_5B, LocalQwenBackend
from .dataset import prepare_tasks
from .experiment import (
    _append_jsonl,
    _exact_mcnemar_p,
    _load_jsonl_index,
    _paired_bootstrap_ci,
    run_episode,
)
from .playbook import format_playbook_block


def main():
    t0 = time.monotonic()
    root = Path("/root/rivermind-data/drsi_playbook_exp/results")
    teacher_pb = json.loads((root / "full_7b" / "playbook.json").read_text(encoding="utf-8"))
    teacher_rules = teacher_pb["consolidated_rules"]
    teacher_block_all = format_playbook_block(teacher_rules)

    student_s2 = [json.loads(l) for l in (root / "full_1.5b" / "stage2_episodes.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]
    cold_by_tid = {r["task_id"]: r for r in student_s2 if r["arm"] == "cold_start"}
    self_all_by_tid = {r["task_id"]: r for r in student_s2 if r["arm"] == "dev_playbook"}
    student_abl = [json.loads(l) for l in (root / "full_1.5b" / "ablation_gated" / "ablation_episodes.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]
    self_top2_by_tid = {r["task_id"]: r for r in student_abl if r["arm"] == "retrieved_top2"}

    out_dir = root / "teacher7b_to_student1.5b"
    out_dir.mkdir(parents=True, exist_ok=True)
    ep_path = out_dir / "episodes.jsonl"
    calls_path = out_dir / "calls.jsonl"
    done = _load_jsonl_index(ep_path, lambda x: (x["arm"], x["task_id"]))

    data = prepare_tasks(stage1_size=40, stage2_size=60)
    backend = LocalQwenBackend(model_path=DEFAULT_MODEL_1_5B)

    def log_call(phase, tid, turn, messages, resp):
        _append_jsonl(calls_path, {
            "ts": time.time(), "phase": phase, "task_id": tid, "turn": turn,
            "input_tokens": resp["input_tokens"], "output_tokens": resp["output_tokens"],
            "latency_ms": resp["latency_ms"], "response": resp["text"],
        })

    t_all_eps, t_top2_eps = [], []
    for tid in data["splits"]["stage2"]:
        task = data["tasks"][tid]

        if ("teacher7b_all10", tid) in done:
            e_all = done[("teacher7b_all10", tid)]
        else:
            e_all = run_episode(backend, task, "teacher7b_all10", teacher_block_all, 3, log_call)
            _append_jsonl(ep_path, e_all)
        t_all_eps.append(e_all)

        rel = retrieve_relevant_rules(task["prompt"], teacher_rules, top_k=2, min_overlap=2)
        if ("teacher7b_retrieved_top2", tid) in done:
            e_top2 = done[("teacher7b_retrieved_top2", tid)]
        else:
            if not rel:
                e_top2 = {**cold_by_tid[tid], "arm": "teacher7b_retrieved_top2", "retrieved_rules": 0}
            else:
                e_top2 = run_episode(backend, task, "teacher7b_retrieved_top2", format_playbook_block(rel), 3, log_call)
                e_top2["retrieved_rules"] = len(rel)
            _append_jsonl(ep_path, e_top2)
        t_top2_eps.append(e_top2)

    s2_ids = data["splits"]["stage2"]
    arms = {
        "student1.5b_cold_start": [cold_by_tid[t] for t in s2_ids],
        "student1.5b_self_all10": [self_all_by_tid[t] for t in s2_ids],
        "student1.5b_self_top2": [self_top2_by_tid[t] for t in s2_ids],
        "teacher7b_all10": t_all_eps,
        "teacher7b_retrieved_top2": t_top2_eps,
    }

    summary = {}
    for name, eps in arms.items():
        n = len(eps)
        w0 = sum(e["weak_turn0_pass"] for e in eps)
        wf = sum(e["weak_final_pass"] for e in eps)
        s0 = sum(e["strong_turn0_pass"] for e in eps)
        sf = sum(e["strong_final_pass"] for e in eps)
        fw0 = [e for e in eps if not e["weak_turn0_pass"]]
        rw = sum(e["weak_final_pass"] for e in fw0)
        summary[name] = {
            "weak_turn0": round(w0 / n, 4), "weak_final": round(wf / n, 4),
            "strong_turn0": round(s0 / n, 4), "strong_final": round(sf / n, 4),
            "weak_to_strong_gap": round((wf - sf) / n, 4),
            "repair_conv_weak": round(rw / len(fw0), 4) if fw0 else None,
            "repair_counts": f"{rw}/{len(fw0)}",
            "mean_turns": round(sum(e["turns_used"] for e in eps) / n, 3),
        }

    paired = {}
    for cand, ref in [
        ("teacher7b_all10", "student1.5b_cold_start"),
        ("teacher7b_retrieved_top2", "student1.5b_cold_start"),
        ("teacher7b_all10", "student1.5b_self_all10"),
        ("teacher7b_retrieved_top2", "student1.5b_self_top2"),
    ]:
        ca = [1.0 if e["strong_final_pass"] else 0.0 for e in arms[cand]]
        cb = [1.0 if e["strong_final_pass"] else 0.0 for e in arms[ref]]
        n10 = sum(1 for x, y in zip(ca, cb) if x == 1.0 and y == 0.0)
        n01 = sum(1 for x, y in zip(ca, cb) if x == 0.0 and y == 1.0)
        paired[f"{cand}_vs_{ref}"] = {
            **_paired_bootstrap_ci(ca, cb),
            "gained": n10, "lost": n01,
            "mcnemar_p": round(_exact_mcnemar_p(n10, n01), 4),
        }

    out = {"wall_seconds": round(time.monotonic() - t0, 2), "arm_summary": summary, "paired_strong_final": paired}
    (out_dir / "summary.json").write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()