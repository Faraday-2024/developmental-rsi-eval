"""Frozen-model experience reuse pilot; mock outputs are pipeline evidence only."""
import argparse
import hashlib
import json
import math
import random
import time
from pathlib import Path

from .backend import DEFAULT_MODEL_7B, LocalQwenBackend, MockBackend
from .dataset import prepare_tasks
from .playbook import (
    consolidate_playbook,
    extract_rules_from_episode,
    format_failure_summary,
    format_matched_raw_trace,
    format_playbook_block,
)
from .sandbox import grade_solution

SOLVE_SYSTEM = (
    "You are an expert Python programmer. Implement the requested function accurately, "
    "handling all boundary and edge cases cleanly. Return ONLY a single ```python ... ``` code block "
    "containing the complete function definition (and any needed stdlib imports). "
    "Do not include example print statements, test assertions, or prose outside the code block."
)


def _append_jsonl(path: Path, record: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as f:
        f.write(json.dumps(record, ensure_ascii=False) + "\n")


def run_episode(backend, task: dict, arm: str, context_block: str, max_turns: int, call_logger, seed: int = 42) -> dict:
    """Solve a task in up to max_turns using weak (public) execution feedback; evaluate final on strong."""
    turns = []
    sys_msg = SOLVE_SYSTEM if not context_block else f"{SOLVE_SYSTEM}\n\n{context_block}"

    for turn_idx in range(max_turns):
        if turn_idx == 0:
            user_msg = (
                f"Implement the function below:\n\n```python\n{task['prompt']}\n```\n"
                "Check edge cases (empty inputs, singletons, zero/negative numbers, duplicates, precision) before answering."
            )
        else:
            prev = turns[-1]["weak"]
            fail_desc = format_failure_summary(prev)
            user_msg = (
                f"Your previous implementation of `{task['entry_point']}` failed.\n\n"
                f"Problem specification:\n```python\n{task['prompt']}\n```\n\n"
                f"Previous code:\n```python\n{prev.get('source') or turns[-1]['raw'][:1200]}\n```\n\n"
                f"Execution feedback from your previous attempt:\n{fail_desc}\n\n"
                "Diagnose the root cause and return the complete corrected implementation in a single ```python ... ``` block."
            )

        messages = [{"role": "system", "content": sys_msg}, {"role": "user", "content": user_msg}]
        resp = backend.generate(messages, max_new_tokens=1024, temperature=0.0, seed=seed)
        call_logger(arm, task["task_id"], turn_idx, messages, resp)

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

    final_raw = turns[-1]["raw"]
    strong_final = grade_solution(final_raw, task, "strong")
    strong_turn0 = strong_final if len(turns) == 1 else grade_solution(turns[0]["raw"], task, "strong")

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


def _exact_mcnemar_p(b: int, c: int) -> float:
    """Two-sided exact binomial McNemar p-value for discordant counts b (A=1,B=0) and c (A=0,B=1)."""
    n = b + c
    if n == 0:
        return 1.0
    k = min(b, c)
    p_one_side = sum(math.comb(n, i) for i in range(k + 1)) * (0.5 ** n)
    return min(1.0, 2.0 * p_one_side)


def _paired_bootstrap_ci(vals_a: list[float], vals_b: list[float], n_boot: int = 2000, seed: int = 42) -> dict:
    assert len(vals_a) == len(vals_b) and len(vals_a) > 0
    n = len(vals_a)
    diffs = [a - b for a, b in zip(vals_a, vals_b)]
    mean_diff = sum(diffs) / n
    rng = random.Random(seed)
    boot = []
    for _ in range(n_boot):
        s = sum(diffs[rng.randrange(n)] for _ in range(n)) / n
        boot.append(s)
    boot.sort()
    lo = boot[int(0.025 * n_boot)]
    hi = boot[int(0.975 * n_boot)]
    return {"mean_diff": round(mean_diff, 4), "ci95": [round(lo, 4), round(hi, 4)]}


def summarize_stage2(episodes_by_arm: dict[str, list[dict]]) -> dict:
    arms = list(episodes_by_arm.keys())
    if not arms or any(not eps for eps in episodes_by_arm.values()):
        raise ValueError("Empty evaluation")
    task_sets = [{e["task_id"] for e in eps} for eps in episodes_by_arm.values()]
    if any(len(ids) != len(episodes_by_arm[arm]) or ids != task_sets[0]
           for arm, ids in zip(arms, task_sets)):
        raise ValueError("Paired arms must contain identical unique task IDs")
    metrics = {}
    for arm, eps in episodes_by_arm.items():
        n = len(eps)
        w0 = sum(e["weak_turn0_pass"] for e in eps)
        wf = sum(e["weak_final_pass"] for e in eps)
        s0 = sum(e["strong_turn0_pass"] for e in eps)
        sf = sum(e["strong_final_pass"] for e in eps)
        failed_w0 = [e for e in eps if not e["weak_turn0_pass"]]
        repaired_w = sum(e["weak_final_pass"] for e in failed_w0)
        failed_s0 = [e for e in eps if not e["strong_turn0_pass"]]
        repaired_s = sum(e["strong_final_pass"] for e in failed_s0)
        metrics[arm] = {
            "n": n,
            "weak_turn0_pass_rate": round(w0 / n, 4),
            "weak_final_pass_rate": round(wf / n, 4),
            "strong_turn0_pass_rate": round(s0 / n, 4),
            "strong_final_pass_rate": round(sf / n, 4),
            "weak_to_strong_gap": round((wf - sf) / n, 4),
            "repair_conversion_weak": round(repaired_w / len(failed_w0), 4) if failed_w0 else None,
            "repair_conversion_strong": round(repaired_s / len(failed_s0), 4) if failed_s0 else None,
            "failed_turn0_weak_count": len(failed_w0),
            "repaired_weak_count": repaired_w,
            "mean_turns": round(sum(e["turns_used"] for e in eps) / n, 3),
            "total_input_tokens": sum(e["total_input_tokens"] for e in eps),
            "total_output_tokens": sum(e["total_output_tokens"] for e in eps),
            "total_latency_s": round(sum(e["total_latency_ms"] for e in eps) / 1000.0, 2),
        }

    # Align by task_id for paired comparisons
    by_task = {arm: {e["task_id"]: e for e in eps} for arm, eps in episodes_by_arm.items()}
    task_ids = sorted(by_task[arms[0]].keys())

    comparisons = {}
    pairs = [
        ("dev_playbook", "cold_start"),
        ("dev_playbook", "matched_raw_trace"),
        ("matched_raw_trace", "cold_start"),
    ]
    for a, b in pairs:
        if a not in by_task or b not in by_task:
            continue
        comp = {}
        for field in ("strong_final_pass", "strong_turn0_pass", "weak_final_pass", "weak_turn0_pass"):
            va = [1.0 if by_task[a][tid][field] else 0.0 for tid in task_ids]
            vb = [1.0 if by_task[b][tid][field] else 0.0 for tid in task_ids]
            n10 = sum(1 for x, y in zip(va, vb) if x == 1.0 and y == 0.0)
            n01 = sum(1 for x, y in zip(va, vb) if x == 0.0 and y == 1.0)
            boot = _paired_bootstrap_ci(va, vb)
            comp[field] = {
                **boot,
                "only_first_passed": n10,
                "only_second_passed": n01,
                "mcnemar_p": round(_exact_mcnemar_p(n10, n01), 4),
            }
        turns_a = [float(by_task[a][tid]["turns_used"]) for tid in task_ids]
        turns_b = [float(by_task[b][tid]["turns_used"]) for tid in task_ids]
        comp["turns_used"] = _paired_bootstrap_ci(turns_a, turns_b)
        comparisons[f"{a}_vs_{b}"] = comp

    return {"arm_metrics": metrics, "paired_comparisons": comparisons,
            "inference_status": "EXPLORATORY_UNADJUSTED_MULTIPLE_COMPARISONS",
            "repair_conversion_warning": "Arm-specific failure subsets; not a paired causal repair effect"}


def write_report(out_dir: Path, summary: dict) -> None:
    m = summary["arm_metrics"]
    comps = summary["paired_comparisons"]
    lines = [
        "# Developmental Playbook Experiment Report",
        "",
        f"- Origin: `{'MOCK_DRY_RUN' if summary['is_mock'] else 'REAL_MODEL_RUN'}`",
        f"- Model: `{summary['model_path']}` (`{summary['gpu_name']}`)",
        f"- Stage 1 tasks: {summary['stage1_count']} | Stage 2 held-out tasks: {summary['stage2_count']} | Max turns: {summary['max_turns']}",
        f"- Consolidated Playbook rules: {summary['playbook_rule_count']} (chars={summary['playbook_chars']}, matched_raw_trace_chars={summary['raw_trace_chars']})",
        "- Scope: engineering pilot; not longitudinal weight development or RSI evidence.",
        "- Raw trace is CHARACTER matched, not token/information matched. Public tasks may be in pretraining.",
        "- Intervals/p-values are exploratory and unadjusted; repair subsets differ by arm.",
        "",
        "## Stage 2 Held-Out Results",
        "",
        "| Arm | Strong@Turn0 | Strong@Final | Weak@Turn0 | Weak@Final | Repair Conv (Weak) | Mean Turns | Latency (s) |",
        "|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for arm in ("cold_start", "matched_raw_trace", "dev_playbook"):
        if arm not in m:
            continue
        r = m[arm]
        conv = f"{r['repair_conversion_weak']:.1%} ({r['repaired_weak_count']}/{r['failed_turn0_weak_count']})" if r["repair_conversion_weak"] is not None else "N/A"
        lines.append(
            f"| {arm} | {r['strong_turn0_pass_rate']:.1%} | {r['strong_final_pass_rate']:.1%} | "
            f"{r['weak_turn0_pass_rate']:.1%} | {r['weak_final_pass_rate']:.1%} | {conv} | "
            f"{r['mean_turns']:.2f} | {r['total_latency_s']:.1f} |"
        )
    lines.extend(["", "## Paired Comparisons (Stage 2)", ""])
    for name, c in comps.items():
        sf = c["strong_final_pass"]
        s0 = c["strong_turn0_pass"]
        lines.append(
            f"- **{name}**: "
            f"Strong@Final diff = `{sf['mean_diff']:+.4f}` 95% CI `{sf['ci95']}` (discordant +{sf['only_first_passed']}/-{sf['only_second_passed']}, McNemar p={sf['mcnemar_p']}); "
            f"Strong@Turn0 diff = `{s0['mean_diff']:+.4f}` 95% CI `{s0['ci95']}`; "
            f"Turns diff = `{c['turns_used']['mean_diff']:+.3f}`"
        )
    (out_dir / "report.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def run_experiment(args) -> dict:
    t_start = time.monotonic()
    stage1_n = args.stage1 if args.stage1 is not None else (10 if args.mode == "smoke" else 40)
    stage2_n = args.stage2 if args.stage2 is not None else (15 if args.mode == "smoke" else 60)

    if min(stage1_n, stage2_n, args.max_turns) <= 0:
        raise ValueError("Task counts and max_turns must be positive")
    if not args.out_dir:
        raise ValueError("An explicit NEW out_dir is required; runs never resume automatically")
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=False)
    data = prepare_tasks(stage1_size=stage1_n, stage2_size=stage2_n)
    manifest = {
        "origin": "MOCK_CPU_ONLY" if args.mock else "REAL_MODEL",
        "config": vars(args), "data_identity": data["identity"],
        "splits": data["splits"],
        "code_sha256": {p.name: hashlib.sha256(p.read_bytes()).hexdigest()
                        for p in sorted(Path(__file__).parent.glob("*.py"))},
    }
    (out_dir / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")

    if args.mock:
        import gzip
        from .dataset import DEFAULT_ARCHIVE
        rows = [json.loads(l) for l in gzip.open(DEFAULT_ARCHIVE, "rt", encoding="utf-8")]
        canon_map = {r["entry_point"]: r["prompt"] + "\n" + r["canonical_solution"] for r in rows}
        backend = MockBackend(canon_map)
    else:
        backend = LocalQwenBackend(model_path=args.model_path)

    # Persist each prompt before inference, including the last request of a failed run.
    generate = backend.generate
    request_count = 0
    def recorded_generate(messages, **options):
        nonlocal request_count
        request_count += 1
        request_id = request_count
        path = out_dir / "requests.jsonl"
        _append_jsonl(path, {"request_id": request_id, "status": "STARTED",
                            "origin": manifest["origin"], "messages": messages,
                            "options": options, "ts": time.time()})
        try:
            response = generate(messages, **options)
        except BaseException as exc:
            _append_jsonl(path, {"request_id": request_id, "status": "ERROR",
                                "error_type": type(exc).__name__, "error": str(exc)[:500]})
            raise
        _append_jsonl(path, {"request_id": request_id, "status": "COMPLETED",
                            "input_tokens": response["input_tokens"],
                            "output_tokens": response["output_tokens"]})
        return {**response, "request_id": request_id}
    backend.generate = recorded_generate

    calls_path = out_dir / "calls.jsonl"
    def log_call(phase, task_id, turn, messages, resp):
        _append_jsonl(calls_path, {
            "origin": manifest["origin"],
            "messages": messages,
            "request_id": resp["request_id"],
            "ts": time.time(),
            "phase": phase,
            "task_id": task_id,
            "turn": turn,
            "input_tokens": resp["input_tokens"],
            "output_tokens": resp["output_tokens"],
            "latency_ms": resp["latency_ms"],
            "peak_vram_bytes": resp["peak_vram_bytes"],
            "finish_reason": resp["finish_reason"],
            "response": resp["text"],
        })

    # Stage 1: Experience Acquisition
    s1_path = out_dir / "stage1_episodes.jsonl"
    raw_rules = []
    raw_traces = []
    for tid in data["splits"]["stage1"]:
        ep = run_episode(backend, data["tasks"][tid], "stage1", "", args.max_turns, log_call)
        rules, trace = extract_rules_from_episode(backend, data["tasks"][tid], ep["turns"], ep["strong_final"], log_call)
        ep["extracted_rules"] = rules
        ep["raw_trace"] = trace
        _append_jsonl(s1_path, ep)
        raw_rules.extend(ep.get("extracted_rules", []))
        if ep.get("raw_trace"):
            raw_traces.append(ep["raw_trace"])

    # Fresh run only: never consume an old playbook or mixed mock/real episodes.
    pb_path = out_dir / "playbook.json"
    playbook_rules = consolidate_playbook(backend, raw_rules, log_call, max_rules=12)
    pb_data = {"raw_rule_count": len(raw_rules), "consolidated_rules": playbook_rules,
               "raw_traces": raw_traces}
    pb_path.write_text(json.dumps(pb_data, ensure_ascii=False, indent=2), encoding="utf-8")
    if not playbook_rules:
        raise RuntimeError("NO_INTERVENTION: no usable rules acquired; stop before Stage 2")

    playbook_block = format_playbook_block(playbook_rules)
    raw_trace_block = format_matched_raw_trace(raw_traces, len(playbook_block))

    # Stage 2: Held-out 3-arm paired evaluation
    s2_path = out_dir / "stage2_episodes.jsonl"
    arms = [
        ("cold_start", ""),
        ("matched_raw_trace", raw_trace_block),
        ("dev_playbook", playbook_block),
    ]
    episodes_by_arm = {arm: [] for arm, _ in arms}
    for tid in data["splits"]["stage2"]:
        task = data["tasks"][tid]
        for arm, ctx_block in arms:
            ep = run_episode(backend, task, arm, ctx_block, args.max_turns, log_call)
            _append_jsonl(s2_path, ep)
            episodes_by_arm[arm].append(ep)

    stats = summarize_stage2(episodes_by_arm)
    summary = {
        "is_mock": bool(backend.is_mock),
        "model_path": args.model_path if not args.mock else "MOCK_CPU_ONLY",
        "gpu_name": backend.gpu_name,
        "mode": args.mode,
        "stage1_count": stage1_n,
        "stage2_count": stage2_n,
        "max_turns": args.max_turns,
        "playbook_rule_count": len(playbook_rules),
        "playbook_chars": len(playbook_block),
        "raw_trace_chars": len(raw_trace_block),
        "wall_seconds": round(time.monotonic() - t_start, 2),
        **stats,
    }
    all_calls = [json.loads(l) for l in calls_path.read_text(encoding="utf-8").splitlines()]
    summary["whole_run_cost"] = {
        "calls": len(all_calls),
        "input_tokens": sum(c["input_tokens"] for c in all_calls),
        "output_tokens": sum(c["output_tokens"] for c in all_calls),
        "inference_latency_ms": sum(c["latency_ms"] for c in all_calls),
        "includes": "acquisition + extraction + consolidation + all evaluation arms",
    }
    (out_dir / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    write_report(out_dir, summary)
    return summary


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--mode", choices=["smoke", "full"], default="smoke")
    p.add_argument("--stage1", type=int, default=None)
    p.add_argument("--stage2", type=int, default=None)
    p.add_argument("--max-turns", type=int, default=3)
    p.add_argument("--model-path", default=DEFAULT_MODEL_7B)
    p.add_argument("--out-dir", default=None)
    p.add_argument("--mock", action="store_true")
    args = p.parse_args()
    summary = run_experiment(args)
    print(json.dumps({"status": "COMPLETED", "is_mock": summary["is_mock"], "arm_metrics": summary["arm_metrics"], "paired_comparisons": summary["paired_comparisons"]}, indent=2))


if __name__ == "__main__":
    main()
