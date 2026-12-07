"""Step 6: Scale Threshold (1.5B vs 7B) & Causal De-Anchoring Intervention on the Same 84 Frozen Errors.

Extends Step 5 (read-only reuse of step5_frozen_error_probe/frozen_errors.json & records.jsonl)
into a complete 5-model x 5-condition controlled matrix under identical decoding
(repetition_penalty=1.0, do_sample=False, max_new_tokens=512, seed=42):

  Models (5):
    - base_1.5b
    - draft_only_grpo_1.5b
    - repair_only_grpo_1.5b
    - dev_grpo_1.5b
    - base_7b (Qwen2.5-7B-Instruct)

  Conditions (5):
    1. informative         (from Step 5 for 1.5B; new for 7B): buggy code + exact error feedback
    2. generic             (from Step 5 for 1.5B; new for 7B): buggy code + uninformative error
    3. misleading          (from Step 5 for 1.5B; new for 7B): buggy code + swapped error from another task
    4. fresh_retry         (from Step 5 for 1.5B; new for 7B): clean Turn-0 prompt, no buggy code, no feedback
    5. deanchored_feedback (NEW for ALL 5 models!):            NO buggy code in prompt, ONLY exact error feedback!

Directly tests:
  - Q1 (De-anchoring intervention): Does stripping toxic buggy code while keeping exact error feedback
    cure the -12% to -27% anchoring poison and allow feedback to beat fresh_retry?
  - Q2 (Developmental scale threshold): Does Qwen2.5-7B cross the threshold where
    Informative > Generic & Informative > Misleading (and resist bad-code anchoring)?
"""
import argparse
import gc
import hashlib
import json
import random
import time
from pathlib import Path

import peft
import torch
import transformers
from peft import PeftModel
from transformers import AutoModelForCausalLM, AutoTokenizer

from .backend import DEFAULT_MODEL_1_5B, DEFAULT_MODEL_7B
from .dataset import prepare_tasks
from .experiment import SOLVE_SYSTEM, _append_jsonl, _exact_mcnemar_p, _load_jsonl_index, _paired_bootstrap_ci
from .mbpp import grade_mbpp, prepare_mbpp_splits
from .sandbox import grade_solution
from .step5_frozen_error_feedback_probe import (
    _did_bootstrap,
    _sha256_file,
    _sha256_obj,
    build_messages,
    generate_pinned_greedy,
)


def make_deanchored_msgs(item: dict, mbpp: dict, he: dict) -> list[dict]:
    """Provide exact execution error feedback WITHOUT pasting the toxic buggy code."""
    bench = item["benchmark"]
    task = mbpp["tasks"][item["task_id"]] if bench == "mbpp" else he["tasks"][item["task_id"]]
    fb = item["informative_feedback"]
    if bench == "mbpp":
        user = (
            f"{task['prompt']}\n\n"
            f"Warning from a prior failed attempt (code omitted): {fb}\n\n"
            "Write a clean, correct implementation from scratch that specifically avoids this failure mode "
            "and handles all edge cases (empty inputs, singletons, zero/negative numbers, duplicates, types)."
        )
    else:
        user = (
            f"Implement the function below:\n\n```python\n{task['prompt']}\n```\n\n"
            f"Warning from a prior failed attempt (code omitted): {fb}\n\n"
            "Write a clean, correct implementation from scratch that specifically avoids this failure mode "
            "and checks all edge cases (empty inputs, singletons, zero/negative numbers, duplicates, precision)."
        )
    return [{"role": "system", "content": SOLVE_SYSTEM}, {"role": "user", "content": user}]


def build_msgs_5cond(item: dict, condition: str, mbpp: dict, he: dict) -> list[dict]:
    if condition == "deanchored_feedback":
        return make_deanchored_msgs(item, mbpp, he)
    return build_messages(item, condition, mbpp, he)


def analyze_5x5(all_records: list[dict], frozen_items: list[dict], models: list[str], conditions: list[str]) -> dict:
    idx = {(r["model"], r["condition"], r["task_id"]): r for r in all_records}
    subsets = {
        "combined_84": [x["task_id"] for x in frozen_items],
        "mbpp_47": [x["task_id"] for x in frozen_items if x["benchmark"] == "mbpp"],
        "humaneval_37": [x["task_id"] for x in frozen_items if x["benchmark"] == "humaneval"],
    }

    report = {}
    for sub_name, tids in subsets.items():
        n = len(tids)
        table = {}
        for m in models:
            table[m] = {}
            for c in conditions:
                rs = [idx[(m, c, t)] for t in tids]
                wp = sum(1 for r in rs if r["weak_pass"])
                sp = sum(1 for r in rs if r["strong_pass"])
                cp = sum(1 for r in rs if r["copied_prev"])
                table[m][c] = {
                    "n": n,
                    "weak_pass": wp,
                    "weak_rate": round(wp / n, 4),
                    "strong_pass": sp,
                    "strong_rate": round(sp / n, 4),
                    "copied": cp,
                    "copy_rate": round(cp / n, 4),
                }

        within = {}
        key_contrasts = [
            ("informative", "generic"),
            ("informative", "misleading"),
            ("informative", "fresh_retry"),
            ("deanchored_feedback", "informative"),
            ("deanchored_feedback", "fresh_retry"),
        ]
        for m in models:
            within[m] = {}
            for c1, c2 in key_contrasts:
                within[m][f"{c1}_vs_{c2}"] = {}
                for field in ("weak_pass", "strong_pass"):
                    va = [1.0 if idx[(m, c1, t)][field] else 0.0 for t in tids]
                    vb = [1.0 if idx[(m, c2, t)][field] else 0.0 for t in tids]
                    n10 = sum(1 for x, y in zip(va, vb) if x == 1.0 and y == 0.0)
                    n01 = sum(1 for x, y in zip(va, vb) if x == 0.0 and y == 1.0)
                    within[m][f"{c1}_vs_{c2}"][field] = {
                        **_paired_bootstrap_ci(va, vb, n_boot=5000, seed=42),
                        "gained": n10,
                        "lost": n01,
                        "mcnemar_p": _exact_mcnemar_p(n10, n01),
                    }

        # Scale threshold DiD: base_7b vs base_1.5b and vs dev_grpo_1.5b
        scale_did = {}
        for ref_m in ("base_1.5b", "dev_grpo_1.5b", "repair_only_grpo_1.5b"):
            entry = {}
            for field in ("weak_pass", "strong_pass"):
                v7_inf = [1.0 if idx[("base_7b", "informative", t)][field] else 0.0 for t in tids]
                v7_gen = [1.0 if idx[("base_7b", "generic", t)][field] else 0.0 for t in tids]
                v7_fr = [1.0 if idx[("base_7b", "fresh_retry", t)][field] else 0.0 for t in tids]
                vr_inf = [1.0 if idx[(ref_m, "informative", t)][field] else 0.0 for t in tids]
                vr_gen = [1.0 if idx[(ref_m, "generic", t)][field] else 0.0 for t in tids]
                vr_fr = [1.0 if idx[(ref_m, "fresh_retry", t)][field] else 0.0 for t in tids]
                entry[f"did_info_minus_generic_{field}"] = _did_bootstrap(v7_inf, v7_gen, vr_inf, vr_gen)
                entry[f"did_info_minus_fresh_{field}"] = _did_bootstrap(v7_inf, v7_fr, vr_inf, vr_fr)
            scale_did[f"base_7b_vs_{ref_m}"] = entry

        report[sub_name] = {"table": table, "within_model": within, "scale_did": scale_did}
    return report


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--max-new-tokens", type=int, default=512)
    p.add_argument("--seed", type=int, default=42)
    args = p.parse_args()

    t0 = time.monotonic()
    res_root = Path("/root/rivermind-data/drsi_playbook_exp/results")
    step5_dir = res_root / "step5_frozen_error_probe"
    out_dir = res_root / "step6_scale_deanchor_probe"
    out_dir.mkdir(parents=True, exist_ok=True)

    frozen_items = json.loads((step5_dir / "frozen_errors.json").read_text(encoding="utf-8"))
    frozen_sha = _sha256_obj(frozen_items)
    mbpp = prepare_mbpp_splits(train_size=120, eval_size=120)
    he = prepare_tasks(stage1_size=40, stage2_size=60)

    # Read Step 5 records (read-only; never touch step5_dir!)
    step5_done = _load_jsonl_index(step5_dir / "records.jsonl", lambda x: (x["model"], x["condition"], x["task_id"]))
    rec_path = out_dir / "new_records.jsonl"
    step6_done = _load_jsonl_index(rec_path, lambda x: (x["model"], x["condition"], x["task_id"]))

    models_15b = [
        ("base_1.5b", None),
        ("draft_only_grpo_1.5b", res_root / "step4_draft_only_1.5b" / "lora_dev_grpo"),
        ("repair_only_grpo_1.5b", res_root / "step4_repair_only_1.5b" / "lora_dev_grpo"),
        ("dev_grpo_1.5b", res_root / "step3_kl_grpo_1.5b" / "lora_dev_grpo"),
    ]
    all_conditions = ["informative", "generic", "misleading", "fresh_retry", "deanchored_feedback"]

    adapter_hashes = {
        name: _sha256_file(adir / "adapter_model.safetensors")
        for name, adir in models_15b if adir is not None
    }
    run_config = {
        "cli_args": vars(args),
        "base_1_5b_path": DEFAULT_MODEL_1_5B,
        "base_7b_path": DEFAULT_MODEL_7B,
        "adapter_safetensors_sha256": adapter_hashes,
        "step5_records_sha256": _sha256_file(step5_dir / "records.jsonl"),
        "frozen_errors_sha256": frozen_sha,
        "frozen_error_count": len(frozen_items),
        "decoding": {
            "do_sample": False, "num_beams": 1, "repetition_penalty": 1.0,
            "max_new_tokens": args.max_new_tokens, "seed": args.seed,
        },
        "conditions": all_conditions,
        "versions": {"torch": torch.__version__, "transformers": transformers.__version__, "peft": peft.__version__},
    }
    (out_dir / "run_config.json").write_text(json.dumps(run_config, indent=2), encoding="utf-8")
    print("STEP 6 CONFIG:", json.dumps(run_config, indent=2), flush=True)

    # 1. Run deanchored_feedback on all four 1.5B models
    tok15 = AutoTokenizer.from_pretrained(DEFAULT_MODEL_1_5B, local_files_only=True)
    for model_name, adapter_dir in models_15b:
        missing = [item for item in frozen_items if (model_name, "deanchored_feedback", item["task_id"]) not in step6_done]
        if not missing:
            print(f"[SKIP] {model_name} deanchored_feedback already done", flush=True)
            continue
        print(f"[RUN] {model_name} deanchored_feedback ({len(missing)} items)...", flush=True)
        base = AutoModelForCausalLM.from_pretrained(
            DEFAULT_MODEL_1_5B, local_files_only=True, dtype=torch.bfloat16,
            device_map={"": "cuda:0"}, attn_implementation="sdpa",
        )
        model = PeftModel.from_pretrained(base, str(adapter_dir)).merge_and_unload() if adapter_dir is not None else base
        model.eval()
        model.requires_grad_(False)
        for item in missing:
            msgs = build_msgs_5cond(item, "deanchored_feedback", mbpp, he)
            resp = generate_pinned_greedy(model, tok15, msgs, max_new_tokens=args.max_new_tokens, seed=args.seed)
            if item["benchmark"] == "mbpp":
                task = mbpp["tasks"][item["task_id"]]
                wg = grade_mbpp(resp["text"], task, "weak")
                sg = grade_mbpp(resp["text"], task, "strong")
            else:
                task = he["tasks"][item["task_id"]]
                wg = grade_solution(resp["text"], task, "weak")
                sg = grade_solution(resp["text"], task, "strong")
            src = wg.get("source") or ""
            copied = bool(item["prev_source"]) and bool(src) and (src.strip() == item["prev_source"].strip())
            rec = {
                "model": model_name, "condition": "deanchored_feedback",
                "benchmark": item["benchmark"], "task_id": item["task_id"],
                "weak_pass": bool(wg["pass"]), "strong_pass": bool(sg["pass"]),
                "weak_status": wg["status"], "strong_status": sg["status"],
                "copied_prev": copied,
                "input_tokens": resp["input_tokens"], "output_tokens": resp["output_tokens"],
                "latency_ms": resp["latency_ms"], "raw": resp["text"], "source": src,
            }
            _append_jsonl(rec_path, rec)
            step6_done[(model_name, "deanchored_feedback", item["task_id"])] = rec
        del model, base
        gc.collect()
        torch.cuda.empty_cache()

    # 2. Run ALL 5 conditions on Qwen2.5-7B-Instruct
    missing_7b = [
        (cond, item)
        for cond in all_conditions
        for item in frozen_items
        if ("base_7b", cond, item["task_id"]) not in step6_done
    ]
    if missing_7b:
        print(f"[RUN] base_7b across 5 conditions ({len(missing_7b)} evaluations)...", flush=True)
        tok7 = AutoTokenizer.from_pretrained(DEFAULT_MODEL_7B, local_files_only=True)
        m7 = AutoModelForCausalLM.from_pretrained(
            DEFAULT_MODEL_7B, local_files_only=True, dtype=torch.bfloat16,
            device_map={"": "cuda:0"}, attn_implementation="sdpa",
        )
        m7.eval()
        m7.requires_grad_(False)
        for cond, item in missing_7b:
            msgs = build_msgs_5cond(item, cond, mbpp, he)
            resp = generate_pinned_greedy(m7, tok7, msgs, max_new_tokens=args.max_new_tokens, seed=args.seed)
            if item["benchmark"] == "mbpp":
                task = mbpp["tasks"][item["task_id"]]
                wg = grade_mbpp(resp["text"], task, "weak")
                sg = grade_mbpp(resp["text"], task, "strong")
            else:
                task = he["tasks"][item["task_id"]]
                wg = grade_solution(resp["text"], task, "weak")
                sg = grade_solution(resp["text"], task, "strong")
            src = wg.get("source") or ""
            copied = bool(item["prev_source"]) and bool(src) and (src.strip() == item["prev_source"].strip())
            rec = {
                "model": "base_7b", "condition": cond,
                "benchmark": item["benchmark"], "task_id": item["task_id"],
                "weak_pass": bool(wg["pass"]), "strong_pass": bool(sg["pass"]),
                "weak_status": wg["status"], "strong_status": sg["status"],
                "copied_prev": copied,
                "input_tokens": resp["input_tokens"], "output_tokens": resp["output_tokens"],
                "latency_ms": resp["latency_ms"], "raw": resp["text"], "source": src,
            }
            _append_jsonl(rec_path, rec)
            step6_done[("base_7b", cond, item["task_id"])] = rec
        del m7
        gc.collect()
        torch.cuda.empty_cache()

    # Merge Step 5 + Step 6 records cleanly in memory for full 5x5 analysis
    merged = {**step5_done, **step6_done}
    model_names = [m for m, _ in models_15b] + ["base_7b"]
    all_records = [merged[(m, c, x["task_id"])] for m in model_names for c in all_conditions for x in frozen_items]
    analysis = analyze_5x5(all_records, frozen_items, model_names, all_conditions)
    summary = {
        "wall_seconds": round(time.monotonic() - t0, 2),
        "run_config": run_config,
        "analysis": analysis,
    }
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2), flush=True)


if __name__ == "__main__":
    main()
