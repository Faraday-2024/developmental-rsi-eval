"""Step 8: 7B Developmental Phase-Transition Probe (Part A) & Self-Owned Failure Counterfactual Probe (Part B).

Part A (84 Frozen Errors, Qwen2.5-7B-Instruct):
  Adds the 3 matched 2-sentence Analysis CoT de-anchored conditions (`deanchored_generic`,
  `deanchored_misleading`, `deanchored_feedback`) on `base_7b` under identical pinned greedy
  decoding (do_sample=False, repetition_penalty=1.0, max_new_tokens=512, seed=42), and merges
  read-only with Step 6 (`base_7b` fresh_retry / deanchored_no_cot / informative / generic /
  misleading) and Step 7 (all four 1.5B models across all 7 conditions) for exact Scale DiD.

Part B (Self-Owned Turn-0 Failures from Step 7's 180-Task E2E Eval, 1.5B models):
  Eliminates foreign-error distraction by testing each of the four 1.5B models ONLY on its
  OWN Turn-0 weak-failing tasks (MBPP+ 120 + HumanEval+ 60). Compares single-turn Turn-1:
    - `self_deanchored_feedback`   (re-graded directly from Step 7 E2E Turn-1, bit-identical)
    - `self_deanchored_generic`    (matched Analysis CoT, generic feedback)
    - `self_deanchored_misleading` (matched Analysis CoT, swapped failure from same benchmark)

Strictly read-only on all Step 1-7 artifacts; writes exclusively to results/step8_scale_phase_and_self_owned/.
"""
import argparse
import gc
import json
import time
from pathlib import Path

import peft
import torch
import transformers
from peft import PeftModel
from transformers import AutoModelForCausalLM, AutoTokenizer

from .backend import DEFAULT_MODEL_1_5B, DEFAULT_MODEL_7B
from .dataset import prepare_tasks
from .experiment import _append_jsonl, _exact_mcnemar_p, _load_jsonl_index, _paired_bootstrap_ci
from .mbpp import grade_mbpp, prepare_mbpp_splits
from .playbook import format_failure_summary
from .sandbox import grade_solution
from .step1_cross_dataset import format_mbpp_failure
from .step5_frozen_error_feedback_probe import (
    _did_bootstrap,
    _sha256_file,
    _sha256_obj,
    generate_pinned_greedy,
)
from .step7_deanchored_contrastive_grpo import (
    GENERIC_FEEDBACK,
    build_probe_msgs,
    make_deanchored_diag_msgs,
)


def run_part_a_7b(
    out_dir: Path,
    frozen_items: list[dict],
    mbpp: dict,
    he: dict,
    step5_dir: Path,
    step6_dir: Path,
    step7_dir: Path,
    max_new_tokens: int = 512,
    seed: int = 42,
) -> dict:
    new_conds = ["deanchored_generic", "deanchored_misleading", "deanchored_feedback"]
    all_conds = [
        "fresh_retry",
        "deanchored_no_cot",
        "deanchored_generic",
        "deanchored_misleading",
        "deanchored_feedback",
        "informative",
        "generic",
    ]

    rec_path = out_dir / "part_a_7b_records.jsonl"
    done = _load_jsonl_index(rec_path, lambda x: (x["model"], x["condition"], x["task_id"]))
    missing = [
        (cond, item)
        for cond in new_conds
        for item in frozen_items
        if ("base_7b", cond, item["task_id"]) not in done
    ]

    if missing:
        print(f"[PART A] Running Qwen2.5-7B-Instruct on {len(missing)} matched-CoT de-anchored cells...", flush=True)
        tok7 = AutoTokenizer.from_pretrained(DEFAULT_MODEL_7B, local_files_only=True)
        m7 = AutoModelForCausalLM.from_pretrained(
            DEFAULT_MODEL_7B,
            local_files_only=True,
            dtype=torch.bfloat16,
            device_map={"": "cuda:0"},
            attn_implementation="sdpa",
        )
        m7.eval()
        m7.requires_grad_(False)
        for cond, item in missing:
            msgs = build_probe_msgs(item, cond, mbpp, he)
            resp = generate_pinned_greedy(m7, tok7, msgs, max_new_tokens=max_new_tokens, seed=seed)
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
                "model": "base_7b",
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
            done[("base_7b", cond, item["task_id"])] = rec
        del m7
        gc.collect()
        torch.cuda.empty_cache()
    else:
        print("[PART A SKIP] base_7b 252 matched-CoT cells already complete", flush=True)

    # Assemble complete 5-model x 7-condition lookup in memory (read-only on Step 5, 6, 7)
    merged = {}
    for line in (step5_dir / "records.jsonl").read_text(encoding="utf-8").splitlines():
        if line.strip():
            r = json.loads(line)
            if r["model"] in ("base_1.5b", "dev_grpo_1.5b") and r["condition"] in ("fresh_retry", "informative", "generic"):
                merged[(r["model"], r["condition"], r["task_id"])] = r
    for line in (step6_dir / "new_records.jsonl").read_text(encoding="utf-8").splitlines():
        if line.strip():
            r = json.loads(line)
            if r["model"] in ("base_1.5b", "dev_grpo_1.5b") and r["condition"] == "deanchored_feedback":
                rc = dict(r)
                rc["condition"] = "deanchored_no_cot"
                merged[(r["model"], "deanchored_no_cot", r["task_id"])] = rc
            elif r["model"] == "base_7b":
                if r["condition"] == "deanchored_feedback":
                    rc = dict(r)
                    rc["condition"] = "deanchored_no_cot"
                    merged[("base_7b", "deanchored_no_cot", r["task_id"])] = rc
                elif r["condition"] in ("fresh_retry", "informative", "generic"):
                    merged[("base_7b", r["condition"], r["task_id"])] = r
    for line in (step7_dir / "probe_records.jsonl").read_text(encoding="utf-8").splitlines():
        if line.strip():
            r = json.loads(line)
            merged[(r["model"], r["condition"], r["task_id"])] = r
    merged.update(done)

    models_all = ["base_1.5b", "dev_grpo_1.5b", "deanchored_grpo_1.5b", "contrastive_fb_grpo_1.5b", "base_7b"]
    subsets = {
        "combined_84": [x["task_id"] for x in frozen_items],
        "mbpp_47": [x["task_id"] for x in frozen_items if x["benchmark"] == "mbpp"],
        "humaneval_37": [x["task_id"] for x in frozen_items if x["benchmark"] == "humaneval"],
    }
    contrasts = [
        ("deanchored_feedback", "deanchored_generic"),
        ("deanchored_feedback", "deanchored_misleading"),
        ("deanchored_feedback", "fresh_retry"),
        ("deanchored_no_cot", "fresh_retry"),
        ("deanchored_generic", "fresh_retry"),
        ("deanchored_feedback", "deanchored_no_cot"),
        ("deanchored_feedback", "informative"),
        ("informative", "generic"),
    ]

    report = {}
    for sub_name, tids in subsets.items():
        n = len(tids)
        table_7b = {}
        for c in all_conds:
            rs = [merged[("base_7b", c, t)] for t in tids]
            wp = sum(1 for r in rs if r["weak_pass"])
            sp = sum(1 for r in rs if r["strong_pass"])
            cp = sum(1 for r in rs if r["copied_prev"])
            table_7b[c] = {
                "n": n,
                "weak_pass": wp,
                "weak_rate": round(wp / n, 4),
                "strong_pass": sp,
                "strong_rate": round(sp / n, 4),
                "copied": cp,
                "copy_rate": round(cp / n, 4),
            }

        within_7b = {}
        for c1, c2 in contrasts:
            within_7b[f"{c1}_vs_{c2}"] = {}
            for field in ("weak_pass", "strong_pass"):
                va = [1.0 if merged[("base_7b", c1, t)][field] else 0.0 for t in tids]
                vb = [1.0 if merged[("base_7b", c2, t)][field] else 0.0 for t in tids]
                n10 = sum(1 for x, y in zip(va, vb) if x == 1.0 and y == 0.0)
                n01 = sum(1 for x, y in zip(va, vb) if x == 0.0 and y == 1.0)
                within_7b[f"{c1}_vs_{c2}"][field] = {
                    **_paired_bootstrap_ci(va, vb, n_boot=5000, seed=42),
                    "gained": n10,
                    "lost": n01,
                    "mcnemar_p": _exact_mcnemar_p(n10, n01),
                }

        scale_did = {}
        for ref_m in ("base_1.5b", "dev_grpo_1.5b", "contrastive_fb_grpo_1.5b"):
            entry = {}
            for field in ("weak_pass", "strong_pass"):
                for c1, c2, tag in (
                    ("deanchored_feedback", "deanchored_generic", "fb_minus_gen"),
                    ("deanchored_feedback", "deanchored_misleading", "fb_minus_misl"),
                    ("deanchored_feedback", "fresh_retry", "fb_minus_fresh"),
                ):
                    va1 = [1.0 if merged[("base_7b", c1, t)][field] else 0.0 for t in tids]
                    va2 = [1.0 if merged[("base_7b", c2, t)][field] else 0.0 for t in tids]
                    vb1 = [1.0 if merged[(ref_m, c1, t)][field] else 0.0 for t in tids]
                    vb2 = [1.0 if merged[(ref_m, c2, t)][field] else 0.0 for t in tids]
                    entry[f"did_{tag}_{field}"] = _did_bootstrap(va1, va2, vb1, vb2)
            scale_did[f"base_7b_vs_{ref_m}"] = entry

        report[sub_name] = {"table_base_7b": table_7b, "within_base_7b": within_7b, "scale_did": scale_did}
    return report


def run_part_b_self_owned(
    out_dir: Path,
    models_spec: list[tuple[str, Path | None]],
    mbpp: dict,
    he: dict,
    step7_dir: Path,
    max_new_tokens: int = 512,
    seed: int = 42,
) -> dict:
    """Counterfactual Turn-1 test ONLY on each model's OWN Turn-0 weak failures (180-task E2E)."""
    e2e_rows = [
        json.loads(l)
        for l in (step7_dir / "e2e_deanchored_episodes.jsonl").read_text(encoding="utf-8").splitlines()
        if l.strip()
    ]
    rec_path = out_dir / "part_b_self_owned_records.jsonl"
    done = _load_jsonl_index(rec_path, lambda x: (x["model"], x["condition"], x["benchmark"], x["task_id"]))

    # Build self-owned Turn-0 failure lists per model, deterministic order, with swapped same-benchmark feedback
    self_fails_by_model = {}
    for model_name, _ in models_spec:
        items = []
        for bench in ("mbpp", "humaneval"):
            fails = [
                ep
                for ep in e2e_rows
                if ep["model"] == model_name and ep["benchmark"] == bench and not ep["weak_turn0_pass"]
            ]
            fails.sort(key=lambda x: x["task_id"])
            fbs = [
                format_mbpp_failure(ep["turns"][0]["weak"]) if bench == "mbpp" else format_failure_summary(ep["turns"][0]["weak"])
                for ep in fails
            ]
            n_f = len(fails)
            for i, ep in enumerate(fails):
                misl_fb = fbs[(i + 1) % n_f] if n_f > 1 else GENERIC_FEEDBACK
                items.append({
                    "model": model_name,
                    "benchmark": bench,
                    "task_id": ep["task_id"],
                    "t0_source": ep["turns"][0]["weak"].get("source") or "",
                    "t1_raw": ep["turns"][1]["raw"],
                    "t1_weak": ep["turns"][1]["weak"],
                    "t1_input_tokens": ep["turns"][1]["input_tokens"],
                    "t1_output_tokens": ep["turns"][1]["output_tokens"],
                    "informative_feedback": fbs[i],
                    "misleading_feedback": misl_fb,
                })
        self_fails_by_model[model_name] = items

    # 1. Materialize Turn-1 `self_deanchored_feedback` directly from Step 7 E2E Turn-1 (CPU strong grading only)
    for model_name, _ in models_spec:
        for item in self_fails_by_model[model_name]:
            key = (model_name, "self_deanchored_feedback", item["benchmark"], item["task_id"])
            if key in done:
                continue
            task = mbpp["tasks"][item["task_id"]] if item["benchmark"] == "mbpp" else he["tasks"][item["task_id"]]
            wg = item["t1_weak"]
            sg = grade_mbpp(item["t1_raw"], task, "strong") if item["benchmark"] == "mbpp" else grade_solution(item["t1_raw"], task, "strong")
            src = wg.get("source") or ""
            copied = bool(item["t0_source"]) and bool(src) and (src.strip() == item["t0_source"].strip())
            rec = {
                "model": model_name,
                "condition": "self_deanchored_feedback",
                "benchmark": item["benchmark"],
                "task_id": item["task_id"],
                "weak_pass": bool(wg["pass"]),
                "strong_pass": bool(sg["pass"]),
                "weak_status": wg["status"],
                "strong_status": sg["status"],
                "copied_prev": copied,
                "input_tokens": item["t1_input_tokens"],
                "output_tokens": item["t1_output_tokens"],
                "raw": item["t1_raw"],
                "source": src,
            }
            _append_jsonl(rec_path, rec)
            done[key] = rec

    # 2. Generate the 2 matched-CoT counterfactual Turn-1 controls on GPU
    tok15 = AutoTokenizer.from_pretrained(DEFAULT_MODEL_1_5B, local_files_only=True)
    for model_name, adapter_dir in models_spec:
        items = self_fails_by_model[model_name]
        missing = [
            (cond, item)
            for cond in ("self_deanchored_generic", "self_deanchored_misleading")
            for item in items
            if (model_name, cond, item["benchmark"], item["task_id"]) not in done
        ]
        if not missing:
            print(f"[PART B SKIP] {model_name} all {len(items)*2} self-owned controls complete", flush=True)
            continue
        print(f"[PART B RUN] {model_name}: {len(missing)} self-owned Turn-1 counterfactuals ({len(items)} own failures)...", flush=True)
        base = AutoModelForCausalLM.from_pretrained(
            DEFAULT_MODEL_1_5B,
            local_files_only=True,
            dtype=torch.bfloat16,
            device_map={"": "cuda:0"},
            attn_implementation="sdpa",
        )
        model = PeftModel.from_pretrained(base, str(adapter_dir)).merge_and_unload() if adapter_dir is not None else base
        model.eval()
        model.requires_grad_(False)

        for cond, item in missing:
            bench = item["benchmark"]
            task = mbpp["tasks"][item["task_id"]] if bench == "mbpp" else he["tasks"][item["task_id"]]
            fb = GENERIC_FEEDBACK if cond == "self_deanchored_generic" else item["misleading_feedback"]
            msgs = make_deanchored_diag_msgs(bench, task, fb)
            resp = generate_pinned_greedy(model, tok15, msgs, max_new_tokens=max_new_tokens, seed=seed)
            if bench == "mbpp":
                wg = grade_mbpp(resp["text"], task, "weak")
                sg = grade_mbpp(resp["text"], task, "strong")
            else:
                wg = grade_solution(resp["text"], task, "weak")
                sg = grade_solution(resp["text"], task, "strong")
            src = wg.get("source") or ""
            copied = bool(item["t0_source"]) and bool(src) and (src.strip() == item["t0_source"].strip())
            rec = {
                "model": model_name,
                "condition": cond,
                "benchmark": bench,
                "task_id": item["task_id"],
                "weak_pass": bool(wg["pass"]),
                "strong_pass": bool(sg["pass"]),
                "weak_status": wg["status"],
                "strong_status": sg["status"],
                "copied_prev": copied,
                "input_tokens": resp["input_tokens"],
                "output_tokens": resp["output_tokens"],
                "raw": resp["text"],
                "source": src,
            }
            _append_jsonl(rec_path, rec)
            done[(model_name, cond, bench, item["task_id"])] = rec

        del model, base
        gc.collect()
        torch.cuda.empty_cache()

    # 3. Statistical analysis per model (combined, mbpp, humaneval)
    conds = ["self_deanchored_feedback", "self_deanchored_generic", "self_deanchored_misleading"]
    report = {}
    for model_name, _ in models_spec:
        items = self_fails_by_model[model_name]
        report[model_name] = {}
        for sub_name, sub_items in [
            ("combined", items),
            ("mbpp", [x for x in items if x["benchmark"] == "mbpp"]),
            ("humaneval", [x for x in items if x["benchmark"] == "humaneval"]),
        ]:
            n = len(sub_items)
            table = {}
            for c in conds:
                rs = [done[(model_name, c, x["benchmark"], x["task_id"])] for x in sub_items]
                wp = sum(1 for r in rs if r["weak_pass"])
                sp = sum(1 for r in rs if r["strong_pass"])
                cp = sum(1 for r in rs if r["copied_prev"])
                table[c] = {
                    "n": n,
                    "weak_pass": wp,
                    "weak_rate": round(wp / max(1, n), 4),
                    "strong_pass": sp,
                    "strong_rate": round(sp / max(1, n), 4),
                    "copied": cp,
                    "copy_rate": round(cp / max(1, n), 4),
                }
            within = {}
            for c1, c2 in (
                ("self_deanchored_feedback", "self_deanchored_generic"),
                ("self_deanchored_feedback", "self_deanchored_misleading"),
            ):
                within[f"{c1}_vs_{c2}"] = {}
                for field in ("weak_pass", "strong_pass"):
                    va = [1.0 if done[(model_name, c1, x["benchmark"], x["task_id"])][field] else 0.0 for x in sub_items]
                    vb = [1.0 if done[(model_name, c2, x["benchmark"], x["task_id"])][field] else 0.0 for x in sub_items]
                    n10 = sum(1 for a, b in zip(va, vb) if a == 1.0 and b == 0.0)
                    n01 = sum(1 for a, b in zip(va, vb) if a == 0.0 and b == 1.0)
                    within[f"{c1}_vs_{c2}"][field] = {
                        **_paired_bootstrap_ci(va, vb, n_boot=5000, seed=42),
                        "gained": n10,
                        "lost": n01,
                        "mcnemar_p": _exact_mcnemar_p(n10, n01),
                    }
            report[model_name][sub_name] = {"table": table, "within": within}
    return report


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--max-new-tokens", type=int, default=512)
    p.add_argument("--seed", type=int, default=42)
    args = p.parse_args()

    t0 = time.monotonic()
    res_root = Path("/root/rivermind-data/drsi_playbook_exp/results")
    step3_dir = res_root / "step3_kl_grpo_1.5b"
    step5_dir = res_root / "step5_frozen_error_probe"
    step6_dir = res_root / "step6_scale_deanchor_probe"
    step7_dir = res_root / "step7_deanchored_contrastive_grpo"
    out_dir = res_root / "step8_scale_phase_and_self_owned"
    out_dir.mkdir(parents=True, exist_ok=True)

    mbpp = prepare_mbpp_splits(train_size=120, eval_size=120)
    he = prepare_tasks(stage1_size=40, stage2_size=60)
    frozen_items = json.loads((step5_dir / "frozen_errors.json").read_text(encoding="utf-8"))

    models_spec = [
        ("base_1.5b", None),
        ("dev_grpo_1.5b", step3_dir / "lora_dev_grpo"),
        ("deanchored_grpo_1.5b", step7_dir / "arm1_deanchored_grpo" / "lora_adapter"),
        ("contrastive_fb_grpo_1.5b", step7_dir / "arm2_contrastive_fb_grpo" / "lora_adapter"),
    ]

    run_config = {
        "cli_args": vars(args),
        "base_1_5b_path": DEFAULT_MODEL_1_5B,
        "base_7b_path": DEFAULT_MODEL_7B,
        "frozen_errors_sha256": _sha256_obj(frozen_items),
        "step7_e2e_sha256": _sha256_file(step7_dir / "e2e_deanchored_episodes.jsonl"),
        "adapter_safetensors_sha256": {
            m: _sha256_file(adir / "adapter_model.safetensors") for m, adir in models_spec if adir is not None
        },
        "decoding": {
            "do_sample": False,
            "num_beams": 1,
            "repetition_penalty": 1.0,
            "max_new_tokens": args.max_new_tokens,
            "seed": args.seed,
        },
        "versions": {"torch": torch.__version__, "transformers": transformers.__version__, "peft": peft.__version__},
    }
    (out_dir / "run_config.json").write_text(json.dumps(run_config, indent=2), encoding="utf-8")

    part_a = run_part_a_7b(
        out_dir, frozen_items, mbpp, he, step5_dir, step6_dir, step7_dir, max_new_tokens=args.max_new_tokens, seed=args.seed
    )
    part_b = run_part_b_self_owned(
        out_dir, models_spec, mbpp, he, step7_dir, max_new_tokens=args.max_new_tokens, seed=args.seed
    )

    summary = {
        "wall_seconds": round(time.monotonic() - t0, 2),
        "run_config": run_config,
        "part_a_7b_phase_transition": part_a,
        "part_b_self_owned_failures": part_b,
    }
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"[STEP 8 COMPLETE] wall_seconds={summary['wall_seconds']}", flush=True)


if __name__ == "__main__":
    main()
