"""Step 1: Cross-dataset validation (HumanEval+ 7B Playbook -> unseen MBPP+ n=120) + Mismatched-Rule Negative Control."""
import argparse
import json
import time
from pathlib import Path

from .ablation_gated import retrieve_relevant_rules
from .backend import DEFAULT_MODEL_1_5B, LocalQwenBackend
from .experiment import SOLVE_SYSTEM, _append_jsonl, _exact_mcnemar_p, _load_jsonl_index, _paired_bootstrap_ci
from .mbpp import grade_mbpp, prepare_mbpp_splits
from .playbook import format_playbook_block


def format_mbpp_failure(grade: dict) -> str:
    ff = grade.get("first_failure") or {}
    parts = [f"status={grade.get('status')} ({grade.get('passed_tests', 0)}/{grade.get('total_tests', 0)} passed)"]
    if ff.get("test"):
        parts.append(f"failed_test={ff['test']}")
    if ff.get("error_type"):
        parts.append(f"error={ff['error_type']}: {ff.get('message', '')}")
    elif ff.get("message"):
        parts.append(f"detail={ff['message']}")
    return " | ".join(parts)


def make_mismatched_rules(rules: list[dict]) -> list[dict]:
    """Negative control: exact same formatting & length, but `when` and `rule` cyclically mismatched across unrelated domains."""
    n = len(rules)
    shift = max(1, n // 2)
    out = []
    for i, r in enumerate(rules):
        other = rules[(i + shift) % n]
        out.append({
            "when": r["when"],
            "rule": other["rule"],
            "anti_pattern": other.get("anti_pattern", ""),
        })
    return out


def run_mbpp_episode(backend, task: dict, arm: str, context_block: str, max_turns: int, call_logger, max_new_tokens: int = 512) -> dict:
    turns = []
    sys_msg = SOLVE_SYSTEM if not context_block else f"{SOLVE_SYSTEM}\n\n{context_block}"

    for turn_idx in range(max_turns):
        if turn_idx == 0:
            user_msg = (
                f"{task['prompt']}\n\n"
                "Handle edge cases (empty inputs, singletons, zero/negative numbers, duplicates, types) before answering."
            )
        else:
            prev = turns[-1]["weak"]
            fail_desc = format_mbpp_failure(prev)
            user_msg = (
                f"Your previous implementation of `{task['entry_point']}` failed.\n\n"
                f"Problem:\n{task['prompt']}\n\n"
                f"Previous code:\n```python\n{prev.get('source') or turns[-1]['raw'][:1000]}\n```\n\n"
                f"Execution feedback:\n{fail_desc}\n\n"
                "Diagnose the root cause and return the complete corrected implementation in a single ```python ... ``` block."
            )
        messages = [{"role": "system", "content": sys_msg}, {"role": "user", "content": user_msg}]
        resp = backend.generate(messages, max_new_tokens=max_new_tokens, temperature=0.0, seed=42)
        call_logger(arm, task["task_id"], turn_idx, resp)
        weak_grade = grade_mbpp(resp["text"], task, "weak")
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

    strong_final = grade_mbpp(turns[-1]["raw"], task, "strong")
    strong_turn0 = strong_final if len(turns) == 1 else grade_mbpp(turns[0]["raw"], task, "strong")
    return {
        "arm": arm,
        "task_id": task["task_id"],
        "turns_used": len(turns),
        "weak_turn0_pass": bool(turns[0]["weak"]["pass"]),
        "weak_final_pass": bool(turns[-1]["weak"]["pass"]),
        "strong_turn0_pass": bool(strong_turn0["pass"]),
        "strong_final_pass": bool(strong_final["pass"]),
        "total_input_tokens": sum(t["input_tokens"] for t in turns),
        "total_output_tokens": sum(t["output_tokens"] for t in turns),
        "total_latency_ms": round(sum(t["latency_ms"] for t in turns), 2),
        "turns": turns,
        "strong_final": strong_final,
    }


def summarize_arms(arms: dict[str, list[dict]], pairs: list[tuple[str, str]]) -> dict:
    arm_summary = {}
    for name, eps in arms.items():
        n = len(eps)
        w0 = sum(e["weak_turn0_pass"] for e in eps)
        wf = sum(e["weak_final_pass"] for e in eps)
        s0 = sum(e["strong_turn0_pass"] for e in eps)
        sf = sum(e["strong_final_pass"] for e in eps)
        fw0 = [e for e in eps if not e["weak_turn0_pass"]]
        rw = sum(e["weak_final_pass"] for e in fw0)
        arm_summary[name] = {
            "n": n,
            "weak_turn0": round(w0 / n, 4),
            "weak_final": round(wf / n, 4),
            "strong_turn0": round(s0 / n, 4),
            "strong_final": round(sf / n, 4),
            "weak_to_strong_gap": round((wf - sf) / n, 4),
            "repair_conv_weak": round(rw / len(fw0), 4) if fw0 else None,
            "repair_counts": f"{rw}/{len(fw0)}",
            "mean_turns": round(sum(e["turns_used"] for e in eps) / n, 3),
        }

    paired = {}
    for a, b in pairs:
        if a not in arms or b not in arms:
            continue
        comp = {}
        for field in ("strong_final_pass", "strong_turn0_pass", "weak_final_pass"):
            va = [1.0 if e[field] else 0.0 for e in arms[a]]
            vb = [1.0 if e[field] else 0.0 for e in arms[b]]
            n10 = sum(1 for x, y in zip(va, vb) if x == 1.0 and y == 0.0)
            n01 = sum(1 for x, y in zip(va, vb) if x == 0.0 and y == 1.0)
            comp[field] = {
                **_paired_bootstrap_ci(va, vb),
                "gained": n10, "lost": n01,
                "mcnemar_p": round(_exact_mcnemar_p(n10, n01), 4),
            }
        paired[f"{a}_vs_{b}"] = comp
    return {"arm_summary": arm_summary, "paired": paired}


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--eval-size", type=int, default=120)
    p.add_argument("--max-turns", type=int, default=3)
    p.add_argument("--model-path", default=DEFAULT_MODEL_1_5B)
    p.add_argument("--out-dir", default="/root/rivermind-data/drsi_playbook_exp/results/step1_mbpp_1.5b")
    args = p.parse_args()

    t0 = time.monotonic()
    data = prepare_mbpp_splits(train_size=120, eval_size=args.eval_size)
    pb_rules = json.loads(Path("/root/rivermind-data/drsi_playbook_exp/results/full_7b/playbook.json").read_text())["consolidated_rules"]
    pb_block = format_playbook_block(pb_rules)
    mismatch_block = format_playbook_block(make_mismatched_rules(pb_rules))

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    ep_path = out_dir / "episodes.jsonl"
    calls_path = out_dir / "calls.jsonl"
    done = _load_jsonl_index(ep_path, lambda x: (x["arm"], x["task_id"]))

    backend = LocalQwenBackend(model_path=args.model_path)
    def log_call(arm, tid, turn, resp):
        _append_jsonl(calls_path, {
            "ts": time.time(), "arm": arm, "task_id": tid, "turn": turn,
            "in_tok": resp["input_tokens"], "out_tok": resp["output_tokens"], "ms": resp["latency_ms"],
        })

    eval_ids = data["splits"]["eval"]
    arms_spec = [
        ("cold_start", ""),
        ("mismatched_rules_ctrl", mismatch_block),
        ("teacher7b_he_playbook", pb_block),
    ]
    arms_out = {name: [] for name, _ in arms_spec}
    for tid in eval_ids:
        task = data["tasks"][tid]
        for arm, ctx in arms_spec:
            if (arm, tid) in done:
                ep = done[(arm, tid)]
            else:
                ep = run_mbpp_episode(backend, task, arm, ctx, args.max_turns, log_call)
                _append_jsonl(ep_path, ep)
            arms_out[arm].append(ep)

    stats = summarize_arms(arms_out, [
        ("teacher7b_he_playbook", "cold_start"),
        ("teacher7b_he_playbook", "mismatched_rules_ctrl"),
        ("mismatched_rules_ctrl", "cold_start"),
    ])
    summary = {
        "wall_seconds": round(time.monotonic() - t0, 2),
        "total_verified_mbpp": data["total_verified"],
        "eval_size": len(eval_ids),
        "playbook_chars": len(pb_block),
        "mismatch_chars": len(mismatch_block),
        **stats,
    }
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()