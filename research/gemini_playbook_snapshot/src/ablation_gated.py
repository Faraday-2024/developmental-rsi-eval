"""Follow-up mechanistic ablation on the exact same Stage-1 Playbook and Stage-2 60 tasks.

Tests whether the fix-vs-break tradeoff in full_7b (+7 gained / -8 lost) comes from
unconditional global-rule distraction on Turn 0 by evaluating:
  1. retrieved_top2: injects only up to 2 rules with lexical overlap >= threshold (0 rules if irrelevant).
  2. repair_only_playbook: clean cold-start Turn 0, Playbook injected ONLY on Turn 1-2 repair.
"""
import argparse
import json
import re
import time
from pathlib import Path

from .backend import DEFAULT_MODEL_7B, LocalQwenBackend
from .dataset import prepare_tasks
from .experiment import (
    SOLVE_SYSTEM,
    _append_jsonl,
    _load_jsonl_index,
    run_episode,
    summarize_stage2,
)
from .playbook import format_failure_summary, format_playbook_block
from .sandbox import grade_solution

STOPWORDS = {
    "the", "and", "for", "that", "this", "with", "from", "into", "when", "your",
    "have", "will", "should", "must", "only", "each", "they", "them", "than",
    "then", "else", "return", "function", "given", "input", "output", "value",
    "values", "check", "ensure", "avoid", "using", "based", "case", "cases",
    "edge", "handling", "dealing", "before", "after", "without", "always",
    "correctly", "explicitly", "condition", "conditions", "logic", "state",
}


def _tokens(text: str) -> set[str]:
    words = re.findall(r"[a-z]{3,}", text.lower())
    return {w for w in words if w not in STOPWORDS}


def retrieve_relevant_rules(task_prompt: str, rules: list[dict], top_k: int = 2, min_overlap: int = 2) -> list[dict]:
    q_toks = _tokens(task_prompt)
    scored = []
    for idx, r in enumerate(rules):
        r_toks = _tokens(f"{r.get('when', '')} {r.get('rule', '')} {r.get('anti_pattern', '')}")
        overlap = len(q_toks & r_toks)
        if overlap >= min_overlap:
            scored.append((overlap, -idx, r))
    scored.sort(reverse=True)
    return [item[2] for item in scored[:top_k]]


def run_repair_only_episode(backend, task: dict, cold_ep: dict, playbook_block: str, max_turns: int, call_logger) -> dict:
    """Reuse exact greedy Turn-0 from cold_start; inject Playbook ONLY on Turn 1..max_turns-1 repair."""
    t0 = cold_ep["turns"][0]
    if t0["weak"]["pass"]:
        # Identical Turn 0 -> zero Turn-0 regression by construction
        return {**cold_ep, "arm": "repair_only_playbook"}

    turns = [t0]
    sys_msg = f"{SOLVE_SYSTEM}\n\n{playbook_block}" if playbook_block else SOLVE_SYSTEM
    for turn_idx in range(1, max_turns):
        prev = turns[-1]["weak"]
        fail_desc = format_failure_summary(prev)
        user_msg = (
            f"Your previous implementation of `{task['entry_point']}` failed.\n\n"
            f"Problem specification:\n```python\n{task['prompt']}\n```\n\n"
            f"Previous code:\n```python\n{prev.get('source') or turns[-1]['raw'][:1200]}\n```\n\n"
            f"Execution feedback from your previous attempt:\n{fail_desc}\n\n"
            "Carefully apply any relevant rule from the checklist above, diagnose the root cause, "
            "and return the complete corrected implementation in a single ```python ... ``` block."
        )
        messages = [{"role": "system", "content": sys_msg}, {"role": "user", "content": user_msg}]
        resp = backend.generate(messages, max_new_tokens=1024, temperature=0.0, seed=42)
        call_logger("repair_only_playbook", task["task_id"], turn_idx, messages, resp)
        weak_grade = grade_solution(resp["text"], task, "weak")
        turns.append({
            "turn": turn_idx,
            "raw": resp["text"],
            "input_tokens": resp["input_tokens"],
            "output_tokens": resp["output_tokens"],
            "latency_ms": resp["latency_ms"],
            "weak": weak_grade,
        })
        if weak_grade["pass"]:
            break

    strong_final = grade_solution(turns[-1]["raw"], task, "strong")
    return {
        "arm": "repair_only_playbook",
        "task_id": task["task_id"],
        "turns_used": len(turns),
        "weak_turn0_pass": False,
        "weak_final_pass": bool(turns[-1]["weak"]["pass"]),
        "strong_turn0_pass": cold_ep["strong_turn0_pass"],
        "strong_final_pass": bool(strong_final["pass"]),
        "total_input_tokens": sum(t["input_tokens"] for t in turns),
        "total_output_tokens": sum(t["output_tokens"] for t in turns),
        "total_latency_ms": round(sum(t["latency_ms"] for t in turns), 2),
        "turns": turns,
        "strong_final": strong_final,
    }


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--base-dir", default="/root/rivermind-data/drsi_playbook_exp/results/full_7b")
    p.add_argument("--model-path", default=DEFAULT_MODEL_7B)
    p.add_argument("--max-turns", type=int, default=3)
    args = p.parse_args()

    base_dir = Path(args.base_dir)
    out_dir = base_dir / "ablation_gated"
    out_dir.mkdir(parents=True, exist_ok=True)

    data = prepare_tasks(stage1_size=40, stage2_size=60)
    pb_data = json.loads((base_dir / "playbook.json").read_text(encoding="utf-8"))
    rules = pb_data["consolidated_rules"]
    playbook_block = format_playbook_block(rules)

    base_s2 = [json.loads(l) for l in (base_dir / "stage2_episodes.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]
    cold_by_tid = {r["task_id"]: r for r in base_s2 if r["arm"] == "cold_start"}
    dev_by_tid = {r["task_id"]: r for r in base_s2 if r["arm"] == "dev_playbook"}

    backend = LocalQwenBackend(model_path=args.model_path)
    calls_path = out_dir / "calls.jsonl"
    def log_call(phase, tid, turn, messages, resp):
        _append_jsonl(calls_path, {
            "ts": time.time(), "phase": phase, "task_id": tid, "turn": turn,
            "input_tokens": resp["input_tokens"], "output_tokens": resp["output_tokens"],
            "latency_ms": resp["latency_ms"], "response": resp["text"],
        })

    ep_path = out_dir / "ablation_episodes.jsonl"
    done = _load_jsonl_index(ep_path, lambda x: (x["arm"], x["task_id"]))

    retrieved_eps, repair_only_eps = [], []
    retrieved_counts = []

    for tid in data["splits"]["stage2"]:
        task = data["tasks"][tid]
        # 1. repair_only_playbook
        if ("repair_only_playbook", tid) in done:
            rep = done[("repair_only_playbook", tid)]
        else:
            rep = run_repair_only_episode(backend, task, cold_by_tid[tid], playbook_block, args.max_turns, log_call)
            _append_jsonl(ep_path, rep)
        repair_only_eps.append(rep)

        # 2. retrieved_top2
        rel = retrieve_relevant_rules(task["prompt"], rules, top_k=2, min_overlap=2)
        retrieved_counts.append(len(rel))
        if ("retrieved_top2", tid) in done:
            ret_ep = done[("retrieved_top2", tid)]
        else:
            if not rel:
                # Zero matched rules -> identical to cold_start
                ret_ep = {**cold_by_tid[tid], "arm": "retrieved_top2", "retrieved_rules": 0}
            else:
                ctx = format_playbook_block(rel)
                ret_ep = run_episode(backend, task, "retrieved_top2", ctx, args.max_turns, log_call)
                ret_ep["retrieved_rules"] = len(rel)
            _append_jsonl(ep_path, ret_ep)
        retrieved_eps.append(ret_ep)

    # Compare all arms
    cold_eps = [cold_by_tid[tid] for tid in data["splits"]["stage2"]]
    dev_eps = [dev_by_tid[tid] for tid in data["splits"]["stage2"]]
    by_arm = {
        "cold_start": cold_eps,
        "dev_playbook_all10": dev_eps,
        "retrieved_top2": retrieved_eps,
        "repair_only_playbook": repair_only_eps,
    }
    stats = summarize_stage2({
        "cold_start": cold_eps,
        "matched_raw_trace": retrieved_eps,  # reuse paired comparator slots cleanly below
        "dev_playbook": repair_only_eps,
    })

    # Compute exact custom pairwise summary
    from .experiment import _paired_bootstrap_ci, _exact_mcnemar_p
    arm_summary = {}
    for name, eps in by_arm.items():
        n = len(eps)
        w0 = sum(e["weak_turn0_pass"] for e in eps)
        wf = sum(e["weak_final_pass"] for e in eps)
        s0 = sum(e["strong_turn0_pass"] for e in eps)
        sf = sum(e["strong_final_pass"] for e in eps)
        fw0 = [e for e in eps if not e["weak_turn0_pass"]]
        rw = sum(e["weak_final_pass"] for e in fw0)
        arm_summary[name] = {
            "weak_turn0": round(w0 / n, 4), "weak_final": round(wf / n, 4),
            "strong_turn0": round(s0 / n, 4), "strong_final": round(sf / n, 4),
            "weak_to_strong_gap": round((wf - sf) / n, 4),
            "repair_conv_weak": round(rw / len(fw0), 4) if fw0 else None,
            "repair_counts": f"{rw}/{len(fw0)}",
            "mean_turns": round(sum(e["turns_used"] for e in eps) / n, 3),
        }

    paired = {}
    for cand in ("retrieved_top2", "repair_only_playbook", "dev_playbook_all10"):
        ca = [1.0 if e["strong_final_pass"] else 0.0 for e in by_arm[cand]]
        cb = [1.0 if e["strong_final_pass"] else 0.0 for e in cold_eps]
        n10 = sum(1 for x, y in zip(ca, cb) if x == 1.0 and y == 0.0)
        n01 = sum(1 for x, y in zip(ca, cb) if x == 0.0 and y == 1.0)
        paired[f"{cand}_vs_cold_start"] = {
            **_paired_bootstrap_ci(ca, cb),
            "gained": n10, "lost": n01,
            "mcnemar_p": round(_exact_mcnemar_p(n10, n01), 4),
        }

    result = {
        "tasks_with_retrieved_rules": sum(1 for c in retrieved_counts if c > 0),
        "avg_retrieved_rules": round(sum(retrieved_counts) / len(retrieved_counts), 2),
        "arm_summary": arm_summary,
        "paired_vs_cold_start_strong_final": paired,
    }
    (out_dir / "ablation_summary.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()