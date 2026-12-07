"""Step 5: Controlled Frozen-Error Feedback-Utilization Causal Dissection.

Directly addresses the core mechanistic question from Codex's post-run review:
  On the EXACT SAME 84 frozen Turn-0 buggy implementations (47 MBPP+ + 37 HumanEval+
  from base_1.5b_diag, zero overlap with training), do trained checkpoints
  (draft-only, repair-only, joint dev-GRPO) genuinely utilize informative execution
  feedback better than the base model, or do they merely edit/re-solve without using
  the specific error signal?

4 Checkpoints (all reused from Step 3/4, zero retraining):
  - base_1.5b
  - draft_only_grpo_1.5b
  - repair_only_grpo_1.5b
  - dev_grpo_1.5b

4 Controlled Feedback Conditions per frozen error (exact same 84 items):
  1. informative: buggy code + exact failing test (actual vs expected / exception)
  2. generic:     buggy code + uninformative "failed one or more tests" (no test/error details)
  3. misleading:  buggy code + swapped failing test from a different task (cyclic shift)
  4. fresh_retry: no buggy code, no feedback (pure Turn-0 re-solve under identical decoding)

Codex-audit hygiene:
  - Explicit repetition_penalty=1.0, do_sample=False, max_new_tokens=512, seed=42
  - Full run_config.json with CLI args, adapter SHA256s, frozen_errors_sha256, library versions
  - Full per-item raw outputs, extracted code, grades, and exact unrounded McNemar p-values
"""
import argparse
import gc
import hashlib
import json
import math
import random
import time
from pathlib import Path

import peft
import torch
import transformers
from peft import PeftModel
from transformers import AutoModelForCausalLM, AutoTokenizer

from .backend import DEFAULT_MODEL_1_5B
from .dataset import prepare_tasks
from .experiment import SOLVE_SYSTEM, _append_jsonl, _exact_mcnemar_p, _load_jsonl_index, _paired_bootstrap_ci
from .mbpp import grade_mbpp, prepare_mbpp_splits
from .playbook import format_failure_summary
from .sandbox import grade_solution
from .step1_cross_dataset import format_mbpp_failure
from .step3_kl_grpo import (
    REPAIR_SYSTEM,
    make_he_draft_msgs,
    make_he_repair_msgs,
    make_mbpp_draft_msgs,
    make_mbpp_repair_msgs,
)


def _sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _sha256_obj(obj) -> str:
    return hashlib.sha256(json.dumps(obj, sort_keys=True, ensure_ascii=False).encode("utf-8")).hexdigest()


def build_frozen_error_set(step3_dir: Path, mbpp: dict, he: dict) -> list[dict]:
    """Extract the exact 84 frozen Turn-0 weak-failing episodes from base_1.5b_diag."""
    mbpp_rows = [json.loads(l) for l in (step3_dir / "eval_mbpp_episodes.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]
    he_rows = [json.loads(l) for l in (step3_dir / "eval_he_episodes.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]

    items = []
    for bench, rows, task_map, fmt_fn in [
        ("mbpp", mbpp_rows, mbpp["tasks"], format_mbpp_failure),
        ("humaneval", he_rows, he["tasks"], format_failure_summary),
    ]:
        base_fails = [r for r in rows if r["arm"] == "base_1.5b_diag" and not r["weak_turn0_pass"]]
        base_fails.sort(key=lambda x: x["task_id"])
        for r in base_fails:
            t0 = r["turns"][0]
            prev_source = t0["weak"].get("source") or ""
            prev_code = prev_source if prev_source else t0["raw"][:900]
            info_fb = fmt_fn(t0["weak"])
            items.append({
                "benchmark": bench,
                "task_id": r["task_id"],
                "entry_point": task_map[r["task_id"]]["entry_point"],
                "prev_source": prev_source,
                "prev_code": prev_code,
                "informative_feedback": info_fb,
                "generic_feedback": "status=FAILED | Your previous implementation failed one or more tests.",
            })

    # Attach deterministic cyclic-shifted misleading feedback within each benchmark
    for bench in ("mbpp", "humaneval"):
        sub = [x for x in items if x["benchmark"] == bench]
        n = len(sub)
        for i, item in enumerate(sub):
            other = sub[(i + 1) % n]
            item["misleading_feedback"] = other["informative_feedback"]
            item["misleading_source_task"] = other["task_id"]

    return items


def build_messages(item: dict, condition: str, mbpp: dict, he: dict) -> list[dict]:
    bench = item["benchmark"]
    task = mbpp["tasks"][item["task_id"]] if bench == "mbpp" else he["tasks"][item["task_id"]]
    if condition == "fresh_retry":
        return make_mbpp_draft_msgs(task) if bench == "mbpp" else make_he_draft_msgs(task)
    fb_key = f"{condition}_feedback"
    fb = item[fb_key]
    if bench == "mbpp":
        return make_mbpp_repair_msgs(task, item["prev_code"], fb)
    return make_he_repair_msgs(task, item["prev_code"], fb)


def generate_pinned_greedy(model, tokenizer, messages: list[dict], max_new_tokens: int = 512, seed: int = 42) -> dict:
    torch.manual_seed(seed)
    text = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    inputs = tokenizer(text, return_tensors="pt", add_special_tokens=False).to("cuda:0")
    in_len = int(inputs.input_ids.shape[1])
    pad_id = tokenizer.pad_token_id if tokenizer.pad_token_id is not None else tokenizer.eos_token_id
    t0 = time.monotonic()
    with torch.inference_mode():
        out = model.generate(
            **inputs,
            do_sample=False,
            num_beams=1,
            repetition_penalty=1.0,
            max_new_tokens=max_new_tokens,
            use_cache=True,
            temperature=None,
            top_p=None,
            top_k=None,
            pad_token_id=pad_id,
        )
    out_ids = out[0, in_len:].tolist()
    return {
        "text": tokenizer.decode(out_ids, skip_special_tokens=True),
        "input_tokens": in_len,
        "output_tokens": len(out_ids),
        "latency_ms": round((time.monotonic() - t0) * 1000.0, 2),
    }


def _did_bootstrap(a1: list[float], a0: list[float], b1: list[float], b0: list[float], n_boot: int = 5000, seed: int = 42) -> dict:
    """Paired bootstrap for Difference-in-Differences: (a1 - a0) - (b1 - b0)."""
    n = len(a1)
    diffs = [(x1 - x0) - (y1 - y0) for x1, x0, y1, y0 in zip(a1, a0, b1, b0)]
    mean_d = sum(diffs) / n
    rng = random.Random(seed)
    boots = sorted(sum(diffs[rng.randrange(n)] for _ in range(n)) / n for _ in range(n_boot))
    return {
        "did": round(mean_d, 4),
        "ci95": [round(boots[int(0.025 * n_boot)], 4), round(boots[int(0.975 * n_boot)], 4)],
    }


def analyze_records(records: list[dict], frozen_items: list[dict], models: list[str], conditions: list[str]) -> dict:
    idx = {(r["model"], r["condition"], r["task_id"]): r for r in records}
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

        # Within-model feedback utilization lifts (strong & weak)
        within = {}
        for m in models:
            within[m] = {}
            for ctrl in ("generic", "misleading", "fresh_retry"):
                within[m][f"informative_vs_{ctrl}"] = {}
                for field in ("weak_pass", "strong_pass"):
                    va = [1.0 if idx[(m, "informative", t)][field] else 0.0 for t in tids]
                    vb = [1.0 if idx[(m, ctrl, t)][field] else 0.0 for t in tids]
                    n10 = sum(1 for x, y in zip(va, vb) if x == 1.0 and y == 0.0)
                    n01 = sum(1 for x, y in zip(va, vb) if x == 0.0 and y == 1.0)
                    boot = _paired_bootstrap_ci(va, vb, n_boot=5000, seed=42)
                    within[m][f"informative_vs_{ctrl}"][field] = {
                        **boot,
                        "gained": n10,
                        "lost": n01,
                        "mcnemar_p": _exact_mcnemar_p(n10, n01),
                    }

        # Between-model paired comparisons on informative + DiD (informative - generic)
        between = {}
        comp_pairs = [
            ("repair_only_grpo_1.5b", "base_1.5b"),
            ("dev_grpo_1.5b", "base_1.5b"),
            ("draft_only_grpo_1.5b", "base_1.5b"),
            ("repair_only_grpo_1.5b", "draft_only_grpo_1.5b"),
            ("dev_grpo_1.5b", "draft_only_grpo_1.5b"),
            ("dev_grpo_1.5b", "repair_only_grpo_1.5b"),
        ]
        for a, b in comp_pairs:
            entry = {}
            for field in ("weak_pass", "strong_pass"):
                va_inf = [1.0 if idx[(a, "informative", t)][field] else 0.0 for t in tids]
                vb_inf = [1.0 if idx[(b, "informative", t)][field] else 0.0 for t in tids]
                va_gen = [1.0 if idx[(a, "generic", t)][field] else 0.0 for t in tids]
                vb_gen = [1.0 if idx[(b, "generic", t)][field] else 0.0 for t in tids]
                n10 = sum(1 for x, y in zip(va_inf, vb_inf) if x == 1.0 and y == 0.0)
                n01 = sum(1 for x, y in zip(va_inf, vb_inf) if x == 0.0 and y == 1.0)
                entry[f"informative_{field}"] = {
                    **_paired_bootstrap_ci(va_inf, vb_inf, n_boot=5000, seed=42),
                    "gained": n10,
                    "lost": n01,
                    "mcnemar_p": _exact_mcnemar_p(n10, n01),
                }
                entry[f"did_info_minus_generic_{field}"] = _did_bootstrap(va_inf, va_gen, vb_inf, vb_gen)
            between[f"{a}_vs_{b}"] = entry

        report[sub_name] = {"table": table, "within_model_feedback_lift": within, "between_model": between}
    return report


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--max-new-tokens", type=int, default=512)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--dry-run", action="store_true", help="Only build & verify frozen_errors.json on CPU")
    args = p.parse_args()

    t0 = time.monotonic()
    res_root = Path("/root/rivermind-data/drsi_playbook_exp/results")
    step3_dir = res_root / "step3_kl_grpo_1.5b"
    out_dir = res_root / "step5_frozen_error_probe"
    out_dir.mkdir(parents=True, exist_ok=True)

    mbpp = prepare_mbpp_splits(train_size=120, eval_size=120)
    he = prepare_tasks(stage1_size=40, stage2_size=60)

    frozen_path = out_dir / "frozen_errors.json"
    if frozen_path.exists():
        frozen_items = json.loads(frozen_path.read_text(encoding="utf-8"))
    else:
        frozen_items = build_frozen_error_set(step3_dir, mbpp, he)
        frozen_path.write_text(json.dumps(frozen_items, ensure_ascii=False, indent=2), encoding="utf-8")

    frozen_sha = _sha256_obj(frozen_items)
    models_spec = [
        ("base_1.5b", None),
        ("draft_only_grpo_1.5b", res_root / "step4_draft_only_1.5b" / "lora_dev_grpo"),
        ("repair_only_grpo_1.5b", res_root / "step4_repair_only_1.5b" / "lora_dev_grpo"),
        ("dev_grpo_1.5b", res_root / "step3_kl_grpo_1.5b" / "lora_dev_grpo"),
    ]
    conditions = ["informative", "generic", "misleading", "fresh_retry"]

    adapter_hashes = {}
    for name, adir in models_spec:
        if adir is not None:
            w = adir / "adapter_model.safetensors"
            adapter_hashes[name] = _sha256_file(w) if w.exists() else "MISSING"

    run_config = {
        "cli_args": vars(args),
        "base_model_path": DEFAULT_MODEL_1_5B,
        "adapter_safetensors_sha256": adapter_hashes,
        "decoding": {
            "do_sample": False,
            "num_beams": 1,
            "repetition_penalty": 1.0,
            "max_new_tokens": args.max_new_tokens,
            "seed": args.seed,
        },
        "frozen_error_count": len(frozen_items),
        "frozen_mbpp_count": sum(1 for x in frozen_items if x["benchmark"] == "mbpp"),
        "frozen_humaneval_count": sum(1 for x in frozen_items if x["benchmark"] == "humaneval"),
        "frozen_errors_sha256": frozen_sha,
        "conditions": conditions,
        "versions": {
            "torch": torch.__version__,
            "transformers": transformers.__version__,
            "peft": peft.__version__,
        },
    }
    (out_dir / "run_config.json").write_text(json.dumps(run_config, indent=2), encoding="utf-8")
    print("RUN CONFIG:", json.dumps(run_config, indent=2), flush=True)
    if args.dry_run:
        return

    rec_path = out_dir / "records.jsonl"
    done = _load_jsonl_index(rec_path, lambda x: (x["model"], x["condition"], x["task_id"]))
    tokenizer = AutoTokenizer.from_pretrained(DEFAULT_MODEL_1_5B, local_files_only=True)

    for model_name, adapter_dir in models_spec:
        missing_pairs = [
            (cond, item)
            for cond in conditions
            for item in frozen_items
            if (model_name, cond, item["task_id"]) not in done
        ]
        if not missing_pairs:
            print(f"[SKIP] {model_name}: all {len(conditions) * len(frozen_items)} already done", flush=True)
            continue

        print(f"[RUN] {model_name}: running {len(missing_pairs)} evaluations...", flush=True)
        base = AutoModelForCausalLM.from_pretrained(
            DEFAULT_MODEL_1_5B, local_files_only=True, dtype=torch.bfloat16,
            device_map={"": "cuda:0"}, attn_implementation="sdpa",
        )
        model = PeftModel.from_pretrained(base, str(adapter_dir)).merge_and_unload() if adapter_dir is not None else base
        model.eval()
        model.requires_grad_(False)

        for cond, item in missing_pairs:
            msgs = build_messages(item, cond, mbpp, he)
            resp = generate_pinned_greedy(model, tokenizer, msgs, max_new_tokens=args.max_new_tokens, seed=args.seed)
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
                "model": model_name,
                "condition": cond,
                "benchmark": item["benchmark"],
                "task_id": item["task_id"],
                "weak_pass": bool(wg["pass"]),
                "strong_pass": bool(sg["pass"]),
                "weak_status": wg["status"],
                "strong_status": sg["status"],
                "copied_prev": copied,
                "input_tokens": resp["input_tokens"],
                "output_tokens": resp["output_tokens"],
                "latency_ms": resp["latency_ms"],
                "raw": resp["text"],
                "source": src,
            }
            _append_jsonl(rec_path, rec)
            done[(model_name, cond, item["task_id"])] = rec

        del model, base
        gc.collect()
        torch.cuda.empty_cache()

    all_records = [done[(m, c, x["task_id"])] for m, _ in models_spec for c in conditions for x in frozen_items]
    analysis = analyze_records(all_records, frozen_items, [m for m, _ in models_spec], conditions)
    summary = {
        "wall_seconds": round(time.monotonic() - t0, 2),
        "run_config": run_config,
        "analysis": analysis,
    }
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2), flush=True)


if __name__ == "__main__":
    main()
