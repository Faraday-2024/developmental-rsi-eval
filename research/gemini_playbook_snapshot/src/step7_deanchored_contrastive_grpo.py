"""Step 7 (Direction A): De-Anchored & Contrastive Feedback-Conditioned GRPO.

Tests whether KL-anchored RL on de-anchored execution feedback (and counterfactual
code-only feedback specificity + exact-failed-test shaping + Epoch-2 on-policy
failure refresh) can induce GENUINE feedback utilization:
  - Primary Test 1 (Pure specificity, ZERO CoT confound):
      deanchored_feedback > deanchored_generic  AND  deanchored_feedback > deanchored_misleading
  - Primary Test 2 (Absolute gain over clean from-scratch solving):
      deanchored_feedback > fresh_retry  AND  deanchored_no_cot > fresh_retry
  - Primary Test 3 (End-to-end multi-turn ID + OOD transfer, pinned repetition_penalty=1.0):
      120 MBPP+ held-out + 60 HumanEval+ Stage-2 OOD (0 overlap with 221 MBPP+ train tasks).

All runs strictly pin repetition_penalty=1.0, log full candidate rollouts & rewards,
compute SHA256 hashes of datasets & adapters, and NEVER modify Step 1-6 artifacts.
"""
import argparse
import gc
import hashlib
import json
import math
import random
import re
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import peft
import torch
import torch.nn.functional as F
import transformers
from peft import LoraConfig, PeftModel, get_peft_model
from transformers import AutoModelForCausalLM, AutoTokenizer

from .backend import DEFAULT_MODEL_1_5B
from .dataset import prepare_tasks
from .experiment import (
    SOLVE_SYSTEM,
    _append_jsonl,
    _exact_mcnemar_p,
    _load_jsonl_index,
    _paired_bootstrap_ci,
)
from .mbpp import grade_mbpp, prepare_mbpp_splits
from .playbook import format_failure_summary
from .sandbox import grade_solution
from .step1_cross_dataset import format_mbpp_failure
from .step3_kl_grpo import (
    _seq_token_logprobs,
    make_he_draft_msgs,
    make_mbpp_draft_msgs,
)
from .step5_frozen_error_feedback_probe import (
    _did_bootstrap,
    _sha256_file,
    _sha256_obj,
    build_messages as build_step5_messages,
    generate_pinned_greedy,
)
from .step6_scale_deanchor_probe import make_deanchored_msgs as make_step6_deanch_no_cot_msgs

GENERIC_FEEDBACK = "status=FAILED | Your previous implementation failed one or more tests."

DEANCHORED_DIAG_SYSTEM = (
    "You are an expert Python programmer debugging from execution feedback alone "
    "(the buggy prior code is intentionally omitted). First write a concise 2-sentence "
    "'Analysis:' identifying the exact failing test input, expected vs actual behavior "
    "(or exception), and the algorithmic/edge-case rule needed to satisfy it. "
    "Then output the complete, clean Python implementation inside a single ```python ... ``` code block."
)


def make_deanchored_diag_msgs(bench: str, task: dict, feedback_text: str) -> list[dict]:
    """Matched de-anchored prompt WITH 2-sentence Analysis scratchpad (NO buggy code)."""
    if bench == "mbpp":
        user = (
            f"{task['prompt']}\n\n"
            f"Execution feedback from a prior failed attempt (buggy code omitted):\n{feedback_text}\n\n"
            "Write a brief Analysis of what this failure reveals, then provide a clean, correct "
            "implementation from scratch in a ```python ... ``` block."
        )
    else:
        user = (
            f"Implement the function below:\n\n```python\n{task['prompt']}\n```\n\n"
            f"Execution feedback from a prior failed attempt (buggy code omitted):\n{feedback_text}\n\n"
            "Write a brief Analysis of what this failure reveals, then provide a clean, correct "
            "implementation from scratch in a ```python ... ``` block."
        )
    return [
        {"role": "system", "content": DEANCHORED_DIAG_SYSTEM},
        {"role": "user", "content": user},
    ]


def _extract_code_char_start(raw_text: str) -> int:
    """Return character offset where the Python code inside ```python starts (or 0)."""
    m = re.search(r"```(?:python)?\s*\n", raw_text)
    if m:
        return m.end()
    m2 = re.search(r"\bdef\s+\w+\s*\(", raw_text)
    if m2:
        return m2.start()
    return 0


def _code_token_start(tokenizer, comp_ids: list[int], raw_text: str) -> int:
    """Map character start of code block to token offset within comp_ids."""
    c_start = _extract_code_char_start(raw_text)
    if c_start <= 0:
        return 0
    prefix_ids = tokenizer(raw_text[:c_start], add_special_tokens=False).input_ids
    idx = min(len(prefix_ids), max(0, len(comp_ids) - 1))
    return idx


def generate_batch_pinned(
    model,
    tokenizer,
    prompt_text: str,
    group_size: int,
    max_new_tokens: int = 448,
    temperature: float = 0.8,
) -> tuple[list[int], list[list[int]], list[str]]:
    prompt_ids = tokenizer(prompt_text, add_special_tokens=False).input_ids
    input_ids = torch.tensor([prompt_ids] * group_size, dtype=torch.long, device="cuda:0")
    attn = torch.ones_like(input_ids)
    eos_id = tokenizer.eos_token_id
    pad_id = tokenizer.pad_token_id if tokenizer.pad_token_id is not None else eos_id
    with torch.inference_mode():
        out = model.generate(
            input_ids=input_ids,
            attention_mask=attn,
            do_sample=True,
            temperature=temperature,
            top_p=0.95,
            repetition_penalty=1.0,
            max_new_tokens=max_new_tokens,
            use_cache=True,
            pad_token_id=pad_id,
        )
    comp_ids_list, texts = [], []
    p_len = len(prompt_ids)
    for i in range(group_size):
        seq = out[i, p_len:].tolist()
        if eos_id in seq:
            seq = seq[: seq.index(eos_id) + 1]
        comp_ids_list.append(seq)
        texts.append(tokenizer.decode(seq, skip_special_tokens=True))
    return prompt_ids, comp_ids_list, texts


def compute_step7_exec_reward(
    raw_text: str,
    task: dict,
    target_fail_idx: int | None,
    use_target_fix_bonus: bool,
) -> tuple[float, dict]:
    wg = grade_mbpp(raw_text, task, "weak")
    src = wg.get("source", "")
    if wg["status"] == "EXTRACTION_ERROR" or not src:
        return -0.5, {
            "weak_pass": False,
            "strong_pass": False,
            "fixed_target_test": False,
            "exec_r": -0.5,
            "target_fix_bonus": 0.0,
            "status": "EXTRACTION_ERROR",
            "src_sha256": "",
        }

    src_hash = hashlib.sha256(src.encode("utf-8")).hexdigest()[:12]
    if wg["pass"]:
        sg = grade_mbpp(raw_text, task, "strong")
        if sg["pass"]:
            return 1.0, {
                "weak_pass": True,
                "strong_pass": True,
                "fixed_target_test": True,
                "exec_r": 1.0,
                "target_fix_bonus": 0.0,
                "status": "STRONG_PASS",
                "src_sha256": src_hash,
            }
        return 0.5, {
            "weak_pass": True,
            "strong_pass": False,
            "fixed_target_test": True,
            "exec_r": 0.5,
            "target_fix_bonus": 0.0,
            "status": "WEAK_ONLY",
            "src_sha256": src_hash,
        }

    frac = wg["passed_tests"] / max(1, wg["total_tests"])
    base_r = round(0.2 * frac, 4)
    fixed_target = False
    target_bonus = 0.0
    if use_target_fix_bonus and target_fail_idx is not None and 0 <= target_fail_idx < len(task["test_list"]):
        # Check specifically if the rollout fixed the exact failing assertion reported in feedback
        ff = wg.get("first_failure") or {}
        if ff.get("case_index") is not None and ff.get("case_index") > target_fail_idx:
            fixed_target = True
        elif ff.get("case_index") != target_fail_idx:
            single_task = {**task, "test_list": [task["test_list"][target_fail_idx]]}
            tg = grade_mbpp(raw_text, single_task, "weak")
            fixed_target = bool(tg["pass"])
        if fixed_target:
            target_bonus = 0.25
    total = round(base_r + target_bonus, 4)
    return total, {
        "weak_pass": False,
        "strong_pass": False,
        "fixed_target_test": fixed_target,
        "exec_r": base_r,
        "target_fix_bonus": target_bonus,
        "status": wg["status"],
        "src_sha256": src_hash,
    }


def _build_train_pool_from_model(
    model,
    tokenizer,
    mbpp: dict,
    train_ids: list[str],
    seed: int,
    max_new_tokens: int = 512,
    cache_path: Path | None = None,
) -> list[dict]:
    """Run pinned greedy Turn-0 on 221 train tasks to build draft + de-anchored repair pool."""
    if cache_path is not None and cache_path.exists():
        return json.loads(cache_path.read_text(encoding="utf-8"))

    model.eval()
    raw_failures = []
    draft_items = []
    for tid in train_ids:
        task = mbpp["tasks"][tid]
        resp = generate_pinned_greedy(model, tokenizer, make_mbpp_draft_msgs(task), max_new_tokens=max_new_tokens, seed=seed)
        wg = grade_mbpp(resp["text"], task, "weak")
        sg = grade_mbpp(resp["text"], task, "strong") if wg["pass"] else {"pass": False}
        if not sg["pass"]:
            draft_items.append({
                "kind": "draft",
                "task_id": tid,
                "messages": make_mbpp_draft_msgs(task),
                "feedback": None,
                "misleading_feedback": None,
                "target_fail_idx": None,
            })
        if not wg["pass"]:
            fb = format_mbpp_failure(wg)
            ff = wg.get("first_failure") or {}
            raw_failures.append({
                "task_id": tid,
                "feedback": fb,
                "target_fail_idx": ff.get("case_index"),
            })

    # Pair each failing task with a deterministic swapped misleading feedback from another task
    repair_items = []
    n_fail = len(raw_failures)
    for i, item in enumerate(raw_failures):
        tid = item["task_id"]
        task = mbpp["tasks"][tid]
        misl_fb = raw_failures[(i + 1) % n_fail]["feedback"] if n_fail > 1 else GENERIC_FEEDBACK
        repair_items.append({
            "kind": "deanchored_repair",
            "task_id": tid,
            "messages": make_deanchored_diag_msgs("mbpp", task, item["feedback"]),
            "misleading_messages": make_deanchored_diag_msgs("mbpp", task, misl_fb),
            "feedback": item["feedback"],
            "misleading_feedback": misl_fb,
            "target_fail_idx": item["target_fail_idx"],
        })

    pool = draft_items + repair_items
    if cache_path is not None:
        cache_path.write_text(json.dumps(pool, ensure_ascii=False), encoding="utf-8")
    return pool


def train_step7_arm(
    arm_dir: Path,
    arm_name: str,
    mbpp: dict,
    train_ids: list[str],
    base_pool: list[dict],
    contrastive: bool,
    epochs: int = 2,
    group_size: int = 6,
    lr: float = 4e-5,
    beta_kl: float = 0.04,
    cf_lambda: float = 0.4,
    seed: int = 42,
    max_steps: int = 0,
) -> dict:
    adapter_dir = arm_dir / "lora_adapter"
    if (adapter_dir / "adapter_config.json").exists() and max_steps == 0:
        print(f"[SKIP] {arm_name} adapter already exists at {adapter_dir}", flush=True)
        return json.loads((adapter_dir / "train_stats.json").read_text(encoding="utf-8"))

    arm_dir.mkdir(parents=True, exist_ok=True)
    t0 = time.monotonic()
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    random.seed(seed)

    tokenizer = AutoTokenizer.from_pretrained(DEFAULT_MODEL_1_5B, local_files_only=True)
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token_id = tokenizer.eos_token_id

    base = AutoModelForCausalLM.from_pretrained(
        DEFAULT_MODEL_1_5B,
        local_files_only=True,
        dtype=torch.bfloat16,
        device_map={"": "cuda:0"},
        attn_implementation="sdpa",
    )
    lora_cfg = LoraConfig(
        r=16,
        lora_alpha=32,
        lora_dropout=0.0,
        bias="none",
        task_type="CAUSAL_LM",
        target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
    )
    model = get_peft_model(base, lora_cfg)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=0.01)

    log_path = arm_dir / "grpo_steps.jsonl"
    if log_path.exists():
        log_path.unlink()

    executor = ThreadPoolExecutor(max_workers=group_size)
    total_updates, skipped_zero_var = 0, 0
    step_idx = 0
    repair_strong_rates, draft_strong_rates, kl_vals, cf_deltas_pos = [], [], [], []
    ep2_refresh_stats = None

    for ep in range(epochs):
        if contrastive and ep == 1 and max_steps == 0:
            # Epoch-2 On-Policy Failure Refresh: harvest live Turn-0 failures of the Epoch-1 policy!
            print(f"  [{arm_name}] Refreshing Epoch-2 pool from live on-policy Turn-0 failures...", flush=True)
            t_ref = time.monotonic()
            ep_pool = _build_train_pool_from_model(
                model,
                tokenizer,
                mbpp,
                train_ids,
                seed=seed + ep,
                max_new_tokens=512,
                cache_path=arm_dir / "ep2_onpolicy_pool.json",
            )
            n_d = sum(1 for x in ep_pool if x["kind"] == "draft")
            n_r = sum(1 for x in ep_pool if x["kind"] == "deanchored_repair")
            ep2_refresh_stats = {"draft_count": n_d, "repair_count": n_r, "refresh_seconds": round(time.monotonic() - t_ref, 2)}
            print(f"  [{arm_name}] Ep-2 on-policy pool: {n_d} draft + {n_r} live failures ({ep2_refresh_stats['refresh_seconds']}s)", flush=True)
        else:
            ep_pool = list(base_pool)

        items = list(ep_pool)
        random.Random(seed + ep).shuffle(items)

        for item in items:
            if max_steps > 0 and step_idx >= max_steps:
                break
            step_idx += 1
            task = mbpp["tasks"][item["task_id"]]
            prompt_text = tokenizer.apply_chat_template(item["messages"], tokenize=False, add_generation_prompt=True)

            model.eval()
            prompt_ids, comp_ids_list, texts = generate_batch_pinned(
                model, tokenizer, prompt_text, group_size=group_size, max_new_tokens=448, temperature=0.8
            )

            futs = [
                executor.submit(
                    compute_step7_exec_reward,
                    txt,
                    task,
                    item.get("target_fail_idx") if item["kind"] == "deanchored_repair" else None,
                    contrastive and item["kind"] == "deanchored_repair",
                )
                for txt in texts
            ]
            graded = [f.result() for f in futs]
            rewards = [g[0] for g in graded]
            infos = [g[1] for g in graded]

            # Detached code-only sequence PMI bonus: log P(code|x,f_real) - log P(code|x,f_misl)
            if contrastive and item["kind"] == "deanchored_repair":
                misl_prompt_text = tokenizer.apply_chat_template(
                    item["misleading_messages"], tokenize=False, add_generation_prompt=True
                )
                misl_prompt_ids = tokenizer(misl_prompt_text, add_special_tokens=False).input_ids
                p_len = len(prompt_ids)
                m_len = len(misl_prompt_ids)
                for i in range(group_size):
                    infos[i]["cf_code_delta"] = 0.0
                    infos[i]["cf_code_pmi_nats"] = 0.0
                    infos[i]["cf_bonus"] = 0.0
                    if infos[i]["weak_pass"] and comp_ids_list[i]:
                        c_ids = comp_ids_list[i]
                        code_off = _code_token_start(tokenizer, c_ids, texts[i])
                        full_real = torch.tensor([prompt_ids + c_ids], dtype=torch.long, device="cuda:0")
                        full_misl = torch.tensor([misl_prompt_ids + c_ids], dtype=torch.long, device="cuda:0")
                        if full_real.shape[1] <= 1600 and full_misl.shape[1] <= 1600 and code_off < len(c_ids):
                            with torch.no_grad():
                                diff = _seq_token_logprobs(model, full_real, p_len)[code_off:] - _seq_token_logprobs(model, full_misl, m_len)[code_off:]
                                delta_mean = float(diff.mean().item())
                                pmi_nats = float(diff.sum().item())
                            bonus = round(cf_lambda * max(0.0, min(3.0, pmi_nats)) / 3.0, 4)
                            infos[i]["cf_code_delta"] = round(delta_mean, 5)
                            infos[i]["cf_code_pmi_nats"] = round(pmi_nats, 4)
                            infos[i]["cf_bonus"] = bonus
                            rewards[i] = round(rewards[i] + bonus, 4)
                            cf_deltas_pos.append(pmi_nats)
            else:
                for i in range(group_size):
                    infos[i]["cf_code_delta"] = 0.0
                    infos[i]["cf_code_pmi_nats"] = 0.0
                    infos[i]["cf_bonus"] = 0.0

            if item["kind"] == "deanchored_repair":
                repair_strong_rates.append(sum(1 for x in infos if x["strong_pass"]) / group_size)
            else:
                draft_strong_rates.append(sum(1 for x in infos if x["strong_pass"]) / group_size)

            mean_r = sum(rewards) / group_size
            var_r = sum((r - mean_r) ** 2 for r in rewards) / group_size
            std_r = math.sqrt(var_r)

            cand_log = [
                {
                    "idx": i,
                    "reward": rewards[i],
                    "exec_r": infos[i]["exec_r"],
                    "target_fix_bonus": infos[i]["target_fix_bonus"],
                    "cf_code_delta": infos[i]["cf_code_delta"],
                    "cf_code_pmi_nats": infos[i]["cf_code_pmi_nats"],
                    "cf_bonus": infos[i]["cf_bonus"],
                    "weak_pass": infos[i]["weak_pass"],
                    "strong_pass": infos[i]["strong_pass"],
                    "fixed_target_test": infos[i]["fixed_target_test"],
                    "status": infos[i]["status"],
                    "src_sha256": infos[i]["src_sha256"],
                    "out_tokens": len(comp_ids_list[i]),
                }
                for i in range(group_size)
            ]

            if std_r < 1e-5:
                skipped_zero_var += 1
                _append_jsonl(
                    log_path,
                    {
                        "step": step_idx,
                        "ep": ep,
                        "kind": item["kind"],
                        "tid": item["task_id"],
                        "mean_r": round(mean_r, 4),
                        "std_r": round(std_r, 4),
                        "updated": False,
                        "candidates": cand_log,
                    },
                )
                continue

            advs = [(r - mean_r) / (std_r + 1e-6) for r in rewards]
            model.train()
            opt.zero_grad(set_to_none=True)

            step_kl = 0.0
            valid_g = 0
            p_len = len(prompt_ids)
            for comp_ids, adv in zip(comp_ids_list, advs):
                if not comp_ids:
                    continue
                full_ids = torch.tensor([prompt_ids + comp_ids], dtype=torch.long, device="cuda:0")
                if full_ids.shape[1] > 1600:
                    continue
                with torch.no_grad():
                    with model.disable_adapter():
                        ref_lp = _seq_token_logprobs(model, full_ids, p_len)
                pol_lp = _seq_token_logprobs(model, full_ids, p_len)
                log_ratio = (ref_lp - pol_lp).clamp(-20.0, 20.0)
                kl = torch.exp(log_ratio) - log_ratio - 1.0
                pg_loss = -(adv * pol_lp).mean()
                kl_mean = kl.mean()
                loss = (pg_loss + beta_kl * kl_mean) / group_size
                loss.backward()
                step_kl += float(kl_mean.detach())
                valid_g += 1

            if valid_g > 0:
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                opt.step()
                total_updates += 1
                avg_kl = step_kl / valid_g
                kl_vals.append(avg_kl)
                _append_jsonl(
                    log_path,
                    {
                        "step": step_idx,
                        "ep": ep,
                        "kind": item["kind"],
                        "tid": item["task_id"],
                        "mean_r": round(mean_r, 4),
                        "std_r": round(std_r, 4),
                        "kl": round(avg_kl, 5),
                        "strong_hits": sum(1 for x in infos if x["strong_pass"]),
                        "updated": True,
                        "candidates": cand_log,
                    },
                )
                if total_updates % 20 == 0:
                    r_win = sum(repair_strong_rates[-20:]) / max(1, len(repair_strong_rates[-20:]))
                    d_win = sum(draft_strong_rates[-20:]) / max(1, len(draft_strong_rates[-20:]))
                    cf_win = sum(cf_deltas_pos[-20:]) / max(1, len(cf_deltas_pos[-20:]))
                    print(
                        f"  [{arm_name} ep={ep+1} step={step_idx} upd={total_updates}] "
                        f"deanch_repair_strong={r_win:.2%} draft_strong={d_win:.2%} cf_delta={cf_win:+.4f} kl={avg_kl:.4f}",
                        flush=True,
                    )
        if max_steps > 0 and step_idx >= max_steps:
            break

    executor.shutdown(wait=False)
    adapter_sha = None
    if max_steps == 0:
        adapter_dir.mkdir(parents=True, exist_ok=True)
        model.save_pretrained(adapter_dir)
        tokenizer.save_pretrained(adapter_dir)
        adapter_sha = _sha256_file(adapter_dir / "adapter_model.safetensors")

    stats = {
        "arm": arm_name,
        "contrastive": contrastive,
        "total_steps": step_idx,
        "total_updates": total_updates,
        "skipped_zero_var": skipped_zero_var,
        "mean_kl": round(sum(kl_vals) / max(1, len(kl_vals)), 5),
        "final_20_repair_strong_rate": round(sum(repair_strong_rates[-20:]) / max(1, len(repair_strong_rates[-20:])), 4),
        "final_20_draft_strong_rate": round(sum(draft_strong_rates[-20:]) / max(1, len(draft_strong_rates[-20:])), 4),
        "mean_cf_code_delta": round(sum(cf_deltas_pos) / max(1, len(cf_deltas_pos)), 5),
        "cf_scored_rollouts": len(cf_deltas_pos),
        "ep2_refresh_stats": ep2_refresh_stats,
        "adapter_safetensors_sha256": adapter_sha,
        "train_seconds": round(time.monotonic() - t0, 2),
    }
    if max_steps == 0:
        (adapter_dir / "train_stats.json").write_text(json.dumps(stats, indent=2), encoding="utf-8")

    del model, base, opt
    gc.collect()
    torch.cuda.empty_cache()
    return stats


def build_probe_msgs(item: dict, condition: str, mbpp: dict, he: dict) -> list[dict]:
    bench = item["benchmark"]
    task = mbpp["tasks"][item["task_id"]] if bench == "mbpp" else he["tasks"][item["task_id"]]
    if condition == "deanchored_feedback":
        return make_deanchored_diag_msgs(bench, task, item["informative_feedback"])
    if condition == "deanchored_generic":
        return make_deanchored_diag_msgs(bench, task, item["generic_feedback"])
    if condition == "deanchored_misleading":
        return make_deanchored_diag_msgs(bench, task, item["misleading_feedback"])
    if condition == "deanchored_no_cot":
        return make_step6_deanch_no_cot_msgs(item, mbpp, he)
    # informative, generic, misleading, fresh_retry reuse exact Step 5 builders
    return build_step5_messages(item, condition, mbpp, he)


def run_frozen_probe(
    out_dir: Path,
    models_spec: list[tuple[str, Path | None]],
    frozen_items: list[dict],
    mbpp: dict,
    he: dict,
    step5_dir: Path,
    step6_dir: Path,
    max_new_tokens: int = 512,
    seed: int = 42,
) -> dict:
    """7-condition counterfactual probe on the exact 84 frozen errors (pinned repetition_penalty=1.0)."""
    conditions = [
        "fresh_retry",
        "deanchored_no_cot",
        "deanchored_generic",
        "deanchored_misleading",
        "deanchored_feedback",
        "informative",
        "generic",
    ]
    # Read-only reuse of identical-decoding Step 5 & Step 6 cells for base_1.5b & dev_grpo_1.5b
    reused = {}
    s5_path = step5_dir / "records.jsonl"
    if s5_path.exists():
        for line in s5_path.read_text(encoding="utf-8").splitlines():
            if line.strip():
                r = json.loads(line)
                if r["model"] in ("base_1.5b", "dev_grpo_1.5b") and r["condition"] in ("fresh_retry", "informative", "generic"):
                    reused[(r["model"], r["condition"], r["task_id"])] = r
    s6_path = step6_dir / "new_records.jsonl"
    if s6_path.exists():
        for line in s6_path.read_text(encoding="utf-8").splitlines():
            if line.strip():
                r = json.loads(line)
                if r["model"] in ("base_1.5b", "dev_grpo_1.5b") and r["condition"] == "deanchored_feedback":
                    r_copy = dict(r)
                    r_copy["condition"] = "deanchored_no_cot"
                    reused[(r["model"], "deanchored_no_cot", r["task_id"])] = r_copy

    rec_path = out_dir / "probe_records.jsonl"
    done = _load_jsonl_index(rec_path, lambda x: (x["model"], x["condition"], x["task_id"]))
    merged = {**reused, **done}

    tok = AutoTokenizer.from_pretrained(DEFAULT_MODEL_1_5B, local_files_only=True)
    for model_name, adapter_dir in models_spec:
        missing = [
            (cond, item)
            for cond in conditions
            for item in frozen_items
            if (model_name, cond, item["task_id"]) not in merged
        ]
        if not missing:
            print(f"[PROBE SKIP] {model_name} all {len(conditions)*len(frozen_items)} cells ready", flush=True)
            continue
        print(f"[PROBE RUN] {model_name}: {len(missing)} evaluations...", flush=True)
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
            msgs = build_probe_msgs(item, cond, mbpp, he)
            resp = generate_pinned_greedy(model, tok, msgs, max_new_tokens=max_new_tokens, seed=seed)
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
            merged[(model_name, cond, item["task_id"])] = rec

        del model, base
        gc.collect()
        torch.cuda.empty_cache()

    # Statistical analysis across combined_84, mbpp_47, humaneval_37
    model_names = [m for m, _ in models_spec]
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
        ("deanchored_feedback", "informative"),
        ("informative", "generic"),
    ]
    report = {}
    for sub_name, tids in subsets.items():
        n = len(tids)
        table = {}
        for m in model_names:
            table[m] = {}
            for c in conditions:
                rs = [merged[(m, c, t)] for t in tids]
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
        for m in model_names:
            within[m] = {}
            for c1, c2 in contrasts:
                within[m][f"{c1}_vs_{c2}"] = {}
                for field in ("weak_pass", "strong_pass"):
                    va = [1.0 if merged[(m, c1, t)][field] else 0.0 for t in tids]
                    vb = [1.0 if merged[(m, c2, t)][field] else 0.0 for t in tids]
                    n10 = sum(1 for x, y in zip(va, vb) if x == 1.0 and y == 0.0)
                    n01 = sum(1 for x, y in zip(va, vb) if x == 0.0 and y == 1.0)
                    within[m][f"{c1}_vs_{c2}"][field] = {
                        **_paired_bootstrap_ci(va, vb, n_boot=5000, seed=42),
                        "gained": n10,
                        "lost": n01,
                        "mcnemar_p": _exact_mcnemar_p(n10, n01),
                    }
        # DiD vs base_1.5b and dev_grpo_1.5b on pure feedback specificity & gain over fresh_retry
        did = {}
        for cand_m in ("deanchored_grpo_1.5b", "contrastive_fb_grpo_1.5b"):
            for ref_m in ("base_1.5b", "dev_grpo_1.5b"):
                entry = {}
                for field in ("weak_pass", "strong_pass"):
                    for c1, c2, tag in (
                        ("deanchored_feedback", "deanchored_generic", "fb_minus_gen"),
                        ("deanchored_feedback", "deanchored_misleading", "fb_minus_misl"),
                        ("deanchored_feedback", "fresh_retry", "fb_minus_fresh"),
                    ):
                        va1 = [1.0 if merged[(cand_m, c1, t)][field] else 0.0 for t in tids]
                        va2 = [1.0 if merged[(cand_m, c2, t)][field] else 0.0 for t in tids]
                        vb1 = [1.0 if merged[(ref_m, c1, t)][field] else 0.0 for t in tids]
                        vb2 = [1.0 if merged[(ref_m, c2, t)][field] else 0.0 for t in tids]
                        entry[f"did_{tag}_{field}"] = _did_bootstrap(va1, va2, vb1, vb2)
                did[f"{cand_m}_vs_{ref_m}"] = entry
        report[sub_name] = {"table": table, "within_model": within, "did": did}
    return report


def run_e2e_deanchored_eval(
    out_dir: Path,
    models_spec: list[tuple[str, Path | None]],
    mbpp: dict,
    he: dict,
    max_new_tokens: int = 512,
    seed: int = 42,
) -> dict:
    """Full 180-task end-to-end multi-turn eval (Turn-0 draft -> Turn-1/2 De-Anchored Repair, rep_pen=1.0)."""
    ep_path = out_dir / "e2e_deanchored_episodes.jsonl"
    done = _load_jsonl_index(ep_path, lambda x: (x["model"], x["benchmark"], x["task_id"]))
    mbpp_ids = mbpp["splits"]["eval"]
    he_ids = he["splits"]["stage2"]
    tok = AutoTokenizer.from_pretrained(DEFAULT_MODEL_1_5B, local_files_only=True)

    for model_name, adapter_dir in models_spec:
        miss_m = [t for t in mbpp_ids if (model_name, "mbpp", t) not in done]
        miss_h = [t for t in he_ids if (model_name, "humaneval", t) not in done]
        if not miss_m and not miss_h:
            print(f"[E2E SKIP] {model_name} all 180 episodes ready", flush=True)
            continue
        print(f"[E2E RUN] {model_name}: MBPP+={len(miss_m)}, HumanEval+={len(miss_h)}...", flush=True)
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

        for bench, tids in (("mbpp", miss_m), ("humaneval", miss_h)):
            for tid in tids:
                task = mbpp["tasks"][tid] if bench == "mbpp" else he["tasks"][tid]
                turns = []
                for turn_idx in range(3):
                    if turn_idx == 0:
                        msgs = make_mbpp_draft_msgs(task) if bench == "mbpp" else make_he_draft_msgs(task)
                    else:
                        prev_w = turns[-1]["weak"]
                        fb = format_mbpp_failure(prev_w) if bench == "mbpp" else format_failure_summary(prev_w)
                        msgs = make_deanchored_diag_msgs(bench, task, fb)
                    resp = generate_pinned_greedy(model, tok, msgs, max_new_tokens=max_new_tokens, seed=seed)
                    wg = grade_mbpp(resp["text"], task, "weak") if bench == "mbpp" else grade_solution(resp["text"], task, "weak")
                    turns.append({
                        "turn": turn_idx,
                        "raw": resp["text"],
                        "input_tokens": resp["input_tokens"],
                        "output_tokens": resp["output_tokens"],
                        "latency_ms": resp["latency_ms"],
                        "weak": wg,
                    })
                    if wg["pass"]:
                        break
                if bench == "mbpp":
                    sf = grade_mbpp(turns[-1]["raw"], task, "strong")
                    s0 = sf if len(turns) == 1 else grade_mbpp(turns[0]["raw"], task, "strong")
                else:
                    sf = grade_solution(turns[-1]["raw"], task, "strong")
                    s0 = sf if len(turns) == 1 else grade_solution(turns[0]["raw"], task, "strong")
                copied = (
                    len(turns) > 1
                    and bool(turns[0]["weak"].get("source"))
                    and turns[0]["weak"].get("source") == turns[1]["weak"].get("source")
                )
                ep = {
                    "model": model_name,
                    "benchmark": bench,
                    "task_id": tid,
                    "turns_used": len(turns),
                    "copied_t0_t1": copied,
                    "weak_turn0_pass": bool(turns[0]["weak"]["pass"]),
                    "weak_final_pass": bool(turns[-1]["weak"]["pass"]),
                    "strong_turn0_pass": bool(s0["pass"]),
                    "strong_final_pass": bool(sf["pass"]),
                    "turns": turns,
                    "strong_final": sf,
                }
                _append_jsonl(ep_path, ep)
                done[(model_name, bench, tid)] = ep

        del model, base
        gc.collect()
        torch.cuda.empty_cache()

    # Summarize ID (MBPP-120), OOD (HE-60), and Combined-180 with exact paired stats
    model_names = [m for m, _ in models_spec]
    key_lists = {
        "mbpp_120": [("mbpp", t) for t in mbpp_ids],
        "humaneval_60": [("humaneval", t) for t in he_ids],
        "combined_180": [("mbpp", t) for t in mbpp_ids] + [("humaneval", t) for t in he_ids],
    }
    out = {}
    for sub_name, keys in key_lists.items():
        n = len(keys)
        metrics = {}
        for m in model_names:
            eps = [done[(m, b, t)] for b, t in keys]
            w0 = sum(1 for e in eps if e["weak_turn0_pass"])
            wf = sum(1 for e in eps if e["weak_final_pass"])
            s0 = sum(1 for e in eps if e["strong_turn0_pass"])
            sf = sum(1 for e in eps if e["strong_final_pass"])
            failed_t0 = [e for e in eps if not e["weak_turn0_pass"]]
            rep_strong = sum(1 for e in failed_t0 if e["strong_final_pass"])
            rep_weak = sum(1 for e in failed_t0 if e["weak_final_pass"])
            copies = sum(1 for e in failed_t0 if e["copied_t0_t1"])
            metrics[m] = {
                "n": n,
                "weak_turn0": w0,
                "weak_turn0_rate": round(w0 / n, 4),
                "weak_final": wf,
                "weak_final_rate": round(wf / n, 4),
                "strong_turn0": s0,
                "strong_turn0_rate": round(s0 / n, 4),
                "strong_final": sf,
                "strong_final_rate": round(sf / n, 4),
                "weak_to_strong_gap": round((wf - sf) / n, 4),
                "failed_turn0_count": len(failed_t0),
                "repair_weak_fixed": rep_weak,
                "repair_weak_rate": round(rep_weak / max(1, len(failed_t0)), 4),
                "repair_strong_fixed": rep_strong,
                "repair_strong_rate": round(rep_strong / max(1, len(failed_t0)), 4),
                "copy_count": copies,
                "copy_rate": round(copies / max(1, len(failed_t0)), 4),
            }
        paired = {}
        for cand_m in ("dev_grpo_1.5b", "deanchored_grpo_1.5b", "contrastive_fb_grpo_1.5b"):
            for ref_m in ("base_1.5b", "dev_grpo_1.5b", "deanchored_grpo_1.5b"):
                if cand_m == ref_m or (cand_m == "dev_grpo_1.5b" and ref_m != "base_1.5b"):
                    continue
                va = [1.0 if done[(cand_m, b, t)]["strong_final_pass"] else 0.0 for b, t in keys]
                vb = [1.0 if done[(ref_m, b, t)]["strong_final_pass"] else 0.0 for b, t in keys]
                n10 = sum(1 for x, y in zip(va, vb) if x == 1.0 and y == 0.0)
                n01 = sum(1 for x, y in zip(va, vb) if x == 0.0 and y == 1.0)
                paired[f"{cand_m}_vs_{ref_m}"] = {
                    **_paired_bootstrap_ci(va, vb, n_boot=5000, seed=42),
                    "gained": n10,
                    "lost": n01,
                    "mcnemar_p": _exact_mcnemar_p(n10, n01),
                }
        out[sub_name] = {"metrics": metrics, "paired_strong_final": paired}
    return out


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--stage", choices=["all", "pool", "arm1", "arm2", "eval"], default="all")
    p.add_argument("--epochs", type=int, default=2)
    p.add_argument("--group-size", type=int, default=6)
    p.add_argument("--lr", type=float, default=4e-5)
    p.add_argument("--beta-kl", type=float, default=0.04)
    p.add_argument("--cf-lambda", type=float, default=0.3)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--max-new-tokens", type=int, default=512)
    p.add_argument("--smoke", action="store_true", help="Fast smoke test on both arms + prompt checks")
    args = p.parse_args()

    t0 = time.monotonic()
    res_root = Path("/root/rivermind-data/drsi_playbook_exp/results")
    step3_dir = res_root / "step3_kl_grpo_1.5b"
    step5_dir = res_root / "step5_frozen_error_probe"
    step6_dir = res_root / "step6_scale_deanchor_probe"
    out_dir = res_root / ("step7_smoke" if args.smoke else "step7_deanchored_contrastive_grpo")
    out_dir.mkdir(parents=True, exist_ok=True)

    mbpp = prepare_mbpp_splits(train_size=120, eval_size=120)
    he = prepare_tasks(stage1_size=40, stage2_size=60)
    frozen_items = json.loads((step5_dir / "frozen_errors.json").read_text(encoding="utf-8"))

    eval_mbpp_set = set(mbpp["splits"]["eval"])
    train_ids = sorted(tid for tid in mbpp["tasks"] if tid not in eval_mbpp_set)
    overlap = set(train_ids) & eval_mbpp_set
    assert len(overlap) == 0, f"DATA LEAKAGE DETECTED: {overlap}"

    active_train_ids = train_ids[:12] if args.smoke else train_ids

    # Build base Turn-0 failure pool on train tasks under pinned repetition_penalty=1.0
    base_pool_path = out_dir / "base_rep1_train_pool.json"
    if not base_pool_path.exists():
        print(f"[POOL] Building pinned rep_pen=1.0 Turn-0 pool over {len(active_train_ids)} non-eval MBPP+ tasks...", flush=True)
        tok = AutoTokenizer.from_pretrained(DEFAULT_MODEL_1_5B, local_files_only=True)
        base_m = AutoModelForCausalLM.from_pretrained(
            DEFAULT_MODEL_1_5B,
            local_files_only=True,
            dtype=torch.bfloat16,
            device_map={"": "cuda:0"},
            attn_implementation="sdpa",
        )
        base_pool = _build_train_pool_from_model(
            base_m, tok, mbpp, active_train_ids, seed=args.seed, max_new_tokens=args.max_new_tokens, cache_path=base_pool_path
        )
        del base_m
        gc.collect()
        torch.cuda.empty_cache()
    else:
        base_pool = json.loads(base_pool_path.read_text(encoding="utf-8"))

    if args.smoke:
        # Ensure smoke test exercises BOTH deanchored_repair and draft steps!
        reps = [x for x in base_pool if x["kind"] == "deanchored_repair"][:2]
        drfs = [x for x in base_pool if x["kind"] == "draft"][:2]
        base_pool = reps + drfs
        assert len(reps) >= 1 and len(drfs) >= 1, f"Smoke pool missing kind: {len(reps)} rep, {len(drfs)} draft"
        # Dry-check all 7 probe prompt builders on 1 MBPP + 1 HumanEval item
        for sample_item in (frozen_items[0], [x for x in frozen_items if x["benchmark"] == "humaneval"][0]):
            for c in ("fresh_retry", "deanchored_no_cot", "deanchored_generic", "deanchored_misleading", "deanchored_feedback", "informative", "generic"):
                msgs = build_probe_msgs(sample_item, c, mbpp, he)
                assert len(msgs) == 2 and msgs[1]["content"].strip(), f"Empty probe msg for {c}"

    n_draft = sum(1 for x in base_pool if x["kind"] == "draft")
    n_rep = sum(1 for x in base_pool if x["kind"] == "deanchored_repair")
    print(f"[POOL READY] {len(base_pool)} prompts ({n_draft} draft + {n_rep} deanchored_repair), eval_overlap=0", flush=True)

    run_config = {
        "cli_args": vars(args),
        "base_1_5b_path": DEFAULT_MODEL_1_5B,
        "train_task_count": len(active_train_ids),
        "train_task_ids_sha256": _sha256_obj(active_train_ids),
        "eval_mbpp_count": len(eval_mbpp_set),
        "eval_he_count": len(he["splits"]["stage2"]),
        "eval_overlap_count": len(overlap),
        "base_pool_counts": {"draft": n_draft, "deanchored_repair": n_rep},
        "base_pool_sha256": _sha256_file(base_pool_path),
        "frozen_errors_sha256": _sha256_obj(frozen_items),
        "decoding_eval": {
            "do_sample": False,
            "num_beams": 1,
            "repetition_penalty": 1.0,
            "max_new_tokens": args.max_new_tokens,
            "seed": args.seed,
        },
        "decoding_train": {
            "do_sample": True,
            "temperature": 0.8,
            "top_p": 0.95,
            "repetition_penalty": 1.0,
            "max_new_tokens": 448,
            "group_size": args.group_size,
        },
        "versions": {"torch": torch.__version__, "transformers": transformers.__version__, "peft": peft.__version__},
    }
    (out_dir / "run_config.json").write_text(json.dumps(run_config, indent=2), encoding="utf-8")

    if args.stage == "pool":
        print(f"[POOL DONE] {round(time.monotonic() - t0, 2)}s", flush=True)
        return

    arm1_dir = out_dir / "arm1_deanchored_grpo"
    arm2_dir = out_dir / "arm2_contrastive_fb_grpo"
    arm1_stats, arm2_stats = None, None

    if args.stage in ("all", "arm1"):
        arm1_stats = train_step7_arm(
            arm1_dir,
            "deanchored_grpo_1.5b",
            mbpp,
            active_train_ids,
            base_pool,
            contrastive=False,
            epochs=args.epochs,
            group_size=args.group_size,
            lr=args.lr,
            beta_kl=args.beta_kl,
            cf_lambda=0.0,
            seed=args.seed,
            max_steps=4 if args.smoke else 0,
        )
        print("[ARM 1 STATS]", json.dumps(arm1_stats, indent=2), flush=True)

    if args.stage in ("all", "arm2"):
        arm2_stats = train_step7_arm(
            arm2_dir,
            "contrastive_fb_grpo_1.5b",
            mbpp,
            active_train_ids,
            base_pool,
            contrastive=True,
            epochs=args.epochs,
            group_size=args.group_size,
            lr=args.lr,
            beta_kl=args.beta_kl,
            cf_lambda=args.cf_lambda,
            seed=args.seed,
            max_steps=4 if args.smoke else 0,
        )
        print("[ARM 2 STATS]", json.dumps(arm2_stats, indent=2), flush=True)

    if args.smoke or args.stage in ("arm1", "arm2"):
        print(f"[STAGE {args.stage} PASS] Finished in {round(time.monotonic() - t0, 2)}s", flush=True)
        return

    if arm1_stats is None and (arm1_dir / "lora_adapter" / "train_stats.json").exists():
        arm1_stats = json.loads((arm1_dir / "lora_adapter" / "train_stats.json").read_text(encoding="utf-8"))
    if arm2_stats is None and (arm2_dir / "lora_adapter" / "train_stats.json").exists():
        arm2_stats = json.loads((arm2_dir / "lora_adapter" / "train_stats.json").read_text(encoding="utf-8"))

    models_spec = [
        ("base_1.5b", None),
        ("dev_grpo_1.5b", step3_dir / "lora_dev_grpo"),
        ("deanchored_grpo_1.5b", arm1_dir / "lora_adapter"),
        ("contrastive_fb_grpo_1.5b", arm2_dir / "lora_adapter"),
    ]
    probe_report = run_frozen_probe(
        out_dir, models_spec, frozen_items, mbpp, he, step5_dir, step6_dir, max_new_tokens=args.max_new_tokens, seed=args.seed
    )
    e2e_report = run_e2e_deanchored_eval(
        out_dir, models_spec, mbpp, he, max_new_tokens=args.max_new_tokens, seed=args.seed
    )

    summary = {
        "wall_seconds": round(time.monotonic() - t0, 2),
        "run_config": run_config,
        "train_stats": {"deanchored_grpo_1.5b": arm1_stats, "contrastive_fb_grpo_1.5b": arm2_stats},
        "frozen_probe_84": probe_report,
        "e2e_deanchored_180": e2e_report,
    }
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print("[STEP 7 COMPLETE]", json.dumps({"wall_seconds": summary["wall_seconds"], "train_stats": summary["train_stats"]}, indent=2), flush=True)


if __name__ == "__main__":
    main()
