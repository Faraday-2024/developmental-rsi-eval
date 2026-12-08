"""Repaired Cycle2 runner: frozen scoring, complete raw journals, isolated outputs.

Equal sampled groups are not equal FLOPs. Three task-averaged checkpoints do not
make a task-only bootstrap estimate training-seed uncertainty. The default stage
is CPU/file preflight; model execution requires an explicit stage selection.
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

from . import cycle2_safety as audit

import peft
import torch
import transformers
from datasets import load_dataset
from peft import LoraConfig, PeftModel, get_peft_model
from transformers import AutoModelForCausalLM, AutoTokenizer

from .backend import DEFAULT_MODEL_1_5B
from .dataset import prepare_tasks
from .experiment import _exact_mcnemar_p, _paired_bootstrap_ci
from .mbpp import grade_mbpp, prepare_mbpp_splits
from .playbook import format_failure_summary
from . import sandbox as _sandbox_mod
from .sandbox import grade_solution

_sandbox_mod._equal = audit.strict_equal
_append_jsonl = audit.append_bound
_load_jsonl_index = audit.load_bound
from .step1_cross_dataset import format_mbpp_failure
from .step3_kl_grpo import (
    _seq_token_logprobs,
    compute_reward,
    make_he_draft_msgs,
    make_mbpp_draft_msgs,
    make_mbpp_repair_msgs,
)
from .step5_frozen_error_feedback_probe import _sha256_file, _sha256_obj
from .step7_deanchored_contrastive_grpo import generate_batch_pinned, make_deanchored_diag_msgs

GSM8K_TEST_PARQUET = "/root/rivermind-data/developmental-rsi-eval/cache/huggingface/hub/datasets--openai--gsm8k/snapshots/740312add88f781978c0658806c59bc2815b9866/main/test-00000-of-00001.parquet"
GSM8K_DATASET_CACHE = None

GSM8K_SYSTEM = (
    "You are an expert mathematical problem solver. Solve the math word problem step by step concisely, "
    "then output the final numerical answer on the last line in the exact format: #### <number>"
)


def generate_pinned_greedy(model, tokenizer, messages, max_new_tokens=512, seed=42):
    torch.manual_seed(seed)
    text = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    inputs = tokenizer(text, return_tensors='pt', add_special_tokens=False).to('cuda:0')
    prompt_ids = inputs.input_ids[0].tolist()
    started = time.monotonic()
    with torch.inference_mode():
        output = model.generate(
            **inputs, do_sample=False, num_beams=1, repetition_penalty=1.0,
            max_new_tokens=max_new_tokens, use_cache=True,
            temperature=None, top_p=None, top_k=None,
            pad_token_id=tokenizer.pad_token_id if tokenizer.pad_token_id is not None else tokenizer.eos_token_id)
    ids = output[0, len(prompt_ids):].tolist()
    return {'text': tokenizer.decode(ids, skip_special_tokens=True),
            'prompt_token_ids': prompt_ids, 'completion_token_ids': ids,
            'input_tokens': len(prompt_ids), 'output_tokens': len(ids),
            'latency_ms': round((time.monotonic()-started)*1000, 2)}


def load_gsm8k_eval_slice(n: int = 100, seed: int = 42) -> list[dict]:
    ds = load_dataset("parquet", data_files={"test": GSM8K_TEST_PARQUET}, split="test", cache_dir=GSM8K_DATASET_CACHE)
    idxs = sorted(random.Random(seed).sample(range(len(ds)), n))
    items = []
    for idx in idxs:
        row = ds[idx]
        m = re.search(r"####\s*([-+]?[\d,\.]+)", row["answer"])
        gold = m.group(1).replace(",", "").strip() if m else ""
        items.append({"idx": int(idx), "task_id": f"gsm8k_{idx}", "question": row["question"], "gold": gold})
    return items


def parse_gsm8k_answer(text: str) -> str | None:
    m = re.findall(r"####\s*\$?\s*([-+]?[\d,]+(?:\.\d+)?)", text)
    if m:
        return m[-1].replace(",", "").strip()
    m2 = re.findall(r"(?:answer is|final answer[:\s]+)\$?\s*([-+]?[\d,]+(?:\.\d+)?)", text, flags=re.IGNORECASE)
    if m2:
        return m2[-1].replace(",", "").strip()
    nums = re.findall(r"[-+]?[\d,]+(?:\.\d+)?", text)
    return nums[-1].replace(",", "").strip() if nums else None


def gsm8k_match(pred: str | None, gold: str) -> bool:
    if pred is None or not gold:
        return False
    try:
        return abs(float(pred) - float(gold)) < 1e-4
    except Exception:
        return pred.strip() == gold.strip()


def build_pinned_train_pool(out_dir: Path, mbpp: dict, train_ids: list[str], seed: int = 42) -> list[dict]:
    """Build exact pinned rep_pen=1.0 base Turn-0 pool on the 221 non-eval MBPP+ train tasks."""
    pool_path = out_dir / "cycle2_rep1_pool.json"
    if pool_path.exists():
        return json.loads(pool_path.read_text(encoding="utf-8"))

    print(f"[CYCLE 2 POOL] Running pinned rep_pen=1.0 Turn-0 on {len(train_ids)} non-eval MBPP+ train tasks...", flush=True)
    tok = AutoTokenizer.from_pretrained(DEFAULT_MODEL_1_5B, local_files_only=True)
    mdl = AutoModelForCausalLM.from_pretrained(
        DEFAULT_MODEL_1_5B, local_files_only=True, dtype=torch.bfloat16,
        device_map={"": "cuda:0"}, attn_implementation="sdpa",
    )
    mdl.eval()
    pool = []
    generation_path = out_dir / 'pool_generations.jsonl'
    generations = audit.load_bound(generation_path, lambda r: tuple(r['key']))
    for tid in train_ids:
        task = mbpp["tasks"][tid]
        resp = audit.generate_or_replay(generation_path, generations, ('pool', tid), mdl, tok,
            make_mbpp_draft_msgs(task), generate_pinned_greedy, max_new_tokens=512, seed=seed)
        wg = grade_mbpp(resp["text"], task, "weak")
        sg = grade_mbpp(resp["text"], task, "strong") if wg["pass"] else {"pass": False}
        if not sg["pass"]:
            pool.append({"kind": "draft", "task_id": tid, "messages": make_mbpp_draft_msgs(task), "prev_source": None})
        if not wg["pass"]:
            prev_code = wg.get("source") or resp["text"][:900]
            fail_desc = format_mbpp_failure(wg)
            pool.append({
                "kind": "repair",
                "task_id": tid,
                "messages": make_mbpp_repair_msgs(task, prev_code, fail_desc),
                "prev_source": wg.get("source") or "",
            })
    del mdl
    gc.collect()
    torch.cuda.empty_cache()
    audit.atomic_json(pool_path, pool)
    return pool


def train_matched_arm(
    arm_dir: Path,
    arm_name: str,
    mbpp: dict,
    pool: list[dict],
    seed: int,
    max_steps: int = 240,
    group_size: int = 6,
    lr: float = 4e-5,
    beta_kl: float = 0.04,
) -> dict:
    if not pool or max_steps < 1 or group_size < 2:
        raise ValueError('Training needs a nonempty pool, positive group limit and at least two candidates')
    adapter_dir = arm_dir / "lora_adapter"
    completed = audit.reject_partial_training(arm_dir, expected={
        'arm':arm_name, 'seed':seed, 'matched_max_steps':max_steps,
        'group_size':group_size, 'lr':lr, 'beta_kl':beta_kl})
    if completed is not None:
        print(f"[SKIP] {arm_name} (seed={seed}) already exists at {adapter_dir}", flush=True)
        return completed

    arm_dir.mkdir(parents=True, exist_ok=True)
    t0 = time.monotonic()
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    random.seed(seed)

    tok = AutoTokenizer.from_pretrained(DEFAULT_MODEL_1_5B, local_files_only=True)
    if tok.pad_token_id is None:
        tok.pad_token_id = tok.eos_token_id

    base = AutoModelForCausalLM.from_pretrained(
        DEFAULT_MODEL_1_5B, local_files_only=True, dtype=torch.bfloat16,
        device_map={"": "cuda:0"}, attn_implementation="sdpa",
    )
    lora_cfg = LoraConfig(
        r=16, lora_alpha=32, lora_dropout=0.0, bias="none", task_type="CAUSAL_LM",
        target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
    )
    model = get_peft_model(base, lora_cfg)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=0.01)

    log_path = arm_dir / "grpo_steps.jsonl"
    rollout_path = arm_dir / 'candidate_generations.jsonl'

    # Build exact matched-step schedule of length `max_steps` cycling shuffled epochs deterministically
    schedule = []
    ep_idx = 0
    while len(schedule) < max_steps:
        chunk = list(pool)
        random.Random(seed * 100 + ep_idx).shuffle(chunk)
        for item in chunk:
            schedule.append((ep_idx, item))
            if len(schedule) >= max_steps:
                break
        ep_idx += 1

    executor = ThreadPoolExecutor(max_workers=group_size)
    total_updates, skipped_zero_var = 0, 0
    kl_vals, strong_rates = [], []

    for step_idx, (ep, item) in enumerate(schedule, start=1):
        task = mbpp["tasks"][item["task_id"]]
        prompt_text = tok.apply_chat_template(item["messages"], tokenize=False, add_generation_prompt=True)

        model.eval()
        prompt_ids, comp_ids_list, texts = generate_batch_pinned(
            model, tok, prompt_text, group_size=group_size, max_new_tokens=448, temperature=0.8
        )
        _append_jsonl(rollout_path, {
            'step': step_idx, 'ep': ep, 'kind': item['kind'], 'task_id': item['task_id'],
            'messages': item['messages'], 'prompt_token_ids': prompt_ids,
            'candidates': [{'idx': i, 'raw': txt, 'completion_token_ids': ids}
                           for i, (txt, ids) in enumerate(zip(texts, comp_ids_list))],
        })
        futs = [executor.submit(compute_reward, txt, task, item["prev_source"]) for txt in texts]
        graded = [f.result() for f in futs]
        rewards = [g[0] for g in graded]
        infos = [g[1] for g in graded]
        strong_rates.append(sum(1 for x in infos if x["strong_pass"]) / group_size)

        mean_r = sum(rewards) / group_size
        std_r = math.sqrt(sum((r - mean_r) ** 2 for r in rewards) / group_size)
        cand_log = [
            {
                "idx": i,
                "reward": rewards[i],
                "weak_pass": infos[i]["weak_pass"],
                "strong_pass": infos[i]["strong_pass"],
                "copied": infos[i]["copied"],
                "status": infos[i]["status"],
                "out_tokens": len(comp_ids_list[i]),
                "raw": texts[i],
                "completion_token_ids": comp_ids_list[i],
            }
            for i in range(group_size)
        ]

        if std_r < 1e-5:
            skipped_zero_var += 1
            _append_jsonl(log_path, {
                "step": step_idx, "ep": ep, "kind": item["kind"], "tid": item["task_id"],
                "mean_r": round(mean_r, 4), "std_r": round(std_r, 4), "updated": False, "candidates": cand_log,
                "prompt_tokens": len(prompt_ids),
            })
            continue

        advs = [(r - mean_r) / (std_r + 1e-6) for r in rewards]
        model.train()
        opt.zero_grad(set_to_none=True)
        p_len = len(prompt_ids)
        step_kl, valid_g = 0.0, 0
        for comp_ids, adv in zip(comp_ids_list, advs):
            if not comp_ids:
                continue
            full_ids = torch.tensor([prompt_ids + comp_ids], dtype=torch.long, device="cuda:0")
            if full_ids.shape[1] > 1600:
                continue
            model.eval()
            with torch.no_grad():
                with model.disable_adapter():
                    ref_lp = _seq_token_logprobs(model, full_ids, p_len)
            model.train()
            pol_lp = _seq_token_logprobs(model, full_ids, p_len)
            log_ratio = (ref_lp - pol_lp).clamp(-20.0, 20.0)
            kl = torch.exp(log_ratio) - log_ratio - 1.0
            loss = (-(adv * pol_lp).mean() + beta_kl * kl.mean()) / group_size
            loss.backward()
            step_kl += float(kl.mean().detach())
            valid_g += 1

        if valid_g > 0:
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            total_updates += 1
            avg_kl = step_kl / valid_g
            kl_vals.append(avg_kl)
            _append_jsonl(log_path, {
                "step": step_idx, "ep": ep, "kind": item["kind"], "tid": item["task_id"],
                "mean_r": round(mean_r, 4), "std_r": round(std_r, 4), "kl": round(avg_kl, 5),
                "strong_hits": sum(1 for x in infos if x["strong_pass"]),
                "updated": True, "candidates": cand_log,
                "prompt_tokens": len(prompt_ids),
            })
            if total_updates % 30 == 0:
                win = sum(strong_rates[-20:]) / max(1, len(strong_rates[-20:]))
                print(f"  [{arm_name} s={seed} step={step_idx}/{max_steps} upd={total_updates}] strong20={win:.2%} kl={avg_kl:.4f}", flush=True)

    executor.shutdown(wait=False)
    adapter_dir.mkdir(parents=True, exist_ok=True)
    model.save_pretrained(adapter_dir)
    tok.save_pretrained(adapter_dir)
    sha = _sha256_file(adapter_dir / "adapter_model.safetensors")

    stats = {
        "arm": arm_name,
        "seed": seed,
        "matched_max_steps": max_steps,
        "budget_unit": "sampled_groups_not_equal_flops",
        "group_size": group_size,
        "lr": lr,
        "beta_kl": beta_kl,
        "run_fingerprint": audit.RUN_FINGERPRINT,
        "total_updates": total_updates,
        "skipped_zero_var": skipped_zero_var,
        "mean_kl": round(sum(kl_vals) / max(1, len(kl_vals)), 5),
        "final_20_strong_rate": round(sum(strong_rates[-20:]) / max(1, len(strong_rates[-20:])), 4),
        "adapter_safetensors_sha256": sha,
        "train_seconds": round(time.monotonic() - t0, 2),
    }
    audit.atomic_json(adapter_dir / 'train_stats.json', stats)
    del model, base, opt
    gc.collect()
    torch.cuda.empty_cache()
    return stats


def evaluate_all_models(
    out_dir: Path,
    models_spec: list[tuple[str, Path | None]],
    mbpp: dict,
    he: dict,
    blind_he_ids: list[str],
    gsm_items: list[dict],
    max_new_tokens: int = 512,
    eval_seed: int = 42,
) -> dict:
    code_ep_path = out_dir / "eval_code_episodes.jsonl"
    gsm_ep_path = out_dir / "eval_gsm8k_records.jsonl"
    done_c = _load_jsonl_index(code_ep_path, lambda x: (x["model"], x["suite"], x["task_id"]))
    done_g = _load_jsonl_index(gsm_ep_path, lambda x: (x["model"], x["task_id"]))
    generation_path = out_dir / 'eval_generations.jsonl'
    generations = _load_jsonl_index(generation_path, lambda r: tuple(r['key']))

    mbpp_ids = mbpp["splits"]["eval"]
    he_s2_ids = he["splits"]["stage2"]
    tok = AutoTokenizer.from_pretrained(DEFAULT_MODEL_1_5B, local_files_only=True)

    suites = [
        ("mbpp_120", "mbpp", mbpp_ids),
        ("he_stage2_60", "humaneval", he_s2_ids),
        ("he_blind_61", "humaneval", blind_he_ids),
    ]

    for model_name, adapter_dir in models_spec:
        miss_code = [
            (sname, bench, tid)
            for sname, bench, tids in suites
            for tid in tids
            if (model_name, sname, tid) not in done_c
        ]
        miss_gsm = [it for it in gsm_items if (model_name, it["task_id"]) not in done_g]
        if not miss_code and not miss_gsm:
            print(f"[EVAL SKIP] {model_name} all 241 code + 100 GSM8K ready", flush=True)
            continue

        print(f"[EVAL RUN] {model_name}: code={len(miss_code)}, gsm8k={len(miss_gsm)}...", flush=True)
        base = AutoModelForCausalLM.from_pretrained(
            DEFAULT_MODEL_1_5B, local_files_only=True, dtype=torch.bfloat16,
            device_map={"": "cuda:0"}, attn_implementation="sdpa",
        )
        model = PeftModel.from_pretrained(base, str(adapter_dir)).merge_and_unload() if adapter_dir is not None else base
        model.eval()
        model.requires_grad_(False)

        for sname, bench, tid in miss_code:
            task = mbpp["tasks"][tid] if bench == "mbpp" else he["tasks"][tid]
            turns = []
            # Turn-0 draft + Turn-1 De-Anchored CoT Repair (if Turn-0 weak fails)
            for turn_idx in range(2):
                if turn_idx == 0:
                    msgs = make_mbpp_draft_msgs(task) if bench == "mbpp" else make_he_draft_msgs(task)
                else:
                    prev_w = turns[-1]["weak"]
                    fb = format_mbpp_failure(prev_w) if bench == "mbpp" else format_failure_summary(prev_w)
                    msgs = make_deanchored_diag_msgs(bench, task, fb)
                resp = audit.generate_or_replay(generation_path, generations,
                    (model_name, sname, tid, turn_idx), model, tok, msgs,
                    generate_pinned_greedy, max_new_tokens=max_new_tokens, seed=eval_seed)
                wg = grade_mbpp(resp["text"], task, "weak") if bench == "mbpp" else grade_solution(resp["text"], task, "weak")
                turns.append({"turn": turn_idx, "raw": resp["text"], "weak": wg,
                              "out_tokens": resp["output_tokens"], 'generation': resp})
                if wg["pass"]:
                    break
            if bench == "mbpp":
                sf = grade_mbpp(turns[-1]["raw"], task, "strong")
                s0 = sf if len(turns) == 1 else grade_mbpp(turns[0]["raw"], task, "strong")
            else:
                sf = grade_solution(turns[-1]["raw"], task, "strong")
                s0 = sf if len(turns) == 1 else grade_solution(turns[0]["raw"], task, "strong")
            ep = {
                "model": model_name,
                "suite": sname,
                "benchmark": bench,
                "task_id": tid,
                "turns_used": len(turns),
                "weak_turn0_pass": bool(turns[0]["weak"]["pass"]),
                "weak_final_pass": bool(turns[-1]["weak"]["pass"]),
                "strong_turn0_pass": bool(s0["pass"]),
                "strong_final_pass": bool(sf["pass"]),
                "t0_status": turns[0]["weak"]["status"],
                "final_status": sf["status"],
                "turns": turns,
                "strong_turn0": s0,
                "strong_final": sf,
                "scorer_version": audit.SCORER_VERSION,
            }
            _append_jsonl(code_ep_path, ep)
            done_c[(model_name, sname, tid)] = ep

        for item in miss_gsm:
            msgs = [{"role": "system", "content": GSM8K_SYSTEM}, {"role": "user", "content": item["question"]}]
            resp = audit.generate_or_replay(generation_path, generations,
                (model_name, 'gsm8k_100', item['task_id'], 0), model, tok, msgs,
                generate_pinned_greedy, max_new_tokens=384, seed=eval_seed)
            pred = parse_gsm8k_answer(resp["text"])
            rec = {
                "model": model_name,
                "task_id": item["task_id"],
                "gold": item["gold"],
                "pred": pred,
                "correct": gsm8k_match(pred, item["gold"]),
                "out_tokens": resp["output_tokens"],
                "raw": resp['text'],
                "generation": resp,
            }
            _append_jsonl(gsm_ep_path, rec)
            done_g[(model_name, item["task_id"])] = rec

        del model, base
        gc.collect()
        torch.cuda.empty_cache()

    # Build comprehensive per-model + 3-seed mean/std + paired stats report
    suite_keys = {
        "mbpp_120": [("mbpp_120", t) for t in mbpp_ids],
        "he_stage2_60": [("he_stage2_60", t) for t in he_s2_ids],
        "he_blind_61": [("he_blind_61", t) for t in blind_he_ids],
        "he_all_ood_121": [("he_stage2_60", t) for t in he_s2_ids] + [("he_blind_61", t) for t in blind_he_ids],
        "combined_241": [("mbpp_120", t) for t in mbpp_ids] + [("he_stage2_60", t) for t in he_s2_ids] + [("he_blind_61", t) for t in blind_he_ids],
    }
    per_model = {}
    for m, _ in models_spec:
        per_model[m] = {}
        for sname, keys in suite_keys.items():
            eps = [done_c[(m, s, t)] for s, t in keys]
            n = len(eps)
            s0 = sum(1 for e in eps if e["strong_turn0_pass"])
            sf = sum(1 for e in eps if e["strong_final_pass"])
            wf = sum(1 for e in eps if e["weak_final_pass"])
            per_model[m][sname] = {
                "n": n,
                "s0": s0, "s0_rate": round(s0 / n, 4),
                "sf": sf, "sf_rate": round(sf / n, 4),
                "wf": wf, "wf_rate": round(wf / n, 4),
                "gap": round((wf - sf) / n, 4),
            }
        gs = [done_g[(m, it["task_id"])] for it in gsm_items]
        gc_n = sum(1 for r in gs if r["correct"])
        per_model[m]["gsm8k_100"] = {"n": len(gs), "correct": gc_n, "acc": round(gc_n / len(gs), 4)}

    # 3-seed aggregation
    seed_agg = {}
    for arm_prefix in ("draft_only", "dev_grpo"):
        seed_models = [m for m, _ in models_spec if m.startswith(f"{arm_prefix}_s")]
        if not seed_models:
            continue
        seed_agg[arm_prefix] = {}
        for sname in list(suite_keys.keys()) + ["gsm8k_100"]:
            if sname == "gsm8k_100":
                vals = [per_model[m][sname]["acc"] for m in seed_models]
                mean_v = sum(vals) / len(vals)
                std_v = math.sqrt(sum((v - mean_v) ** 2 for v in vals) / max(1, len(vals) - 1)) if len(vals) > 1 else 0.0
                seed_agg[arm_prefix][sname] = {"mean": round(mean_v, 4), "std": round(std_v, 4), "per_seed": vals}
            else:
                v0 = [per_model[m][sname]["s0_rate"] for m in seed_models]
                vf = [per_model[m][sname]["sf_rate"] for m in seed_models]
                m0, mf = sum(v0) / len(v0), sum(vf) / len(vf)
                sd0 = math.sqrt(sum((x - m0) ** 2 for x in v0) / max(1, len(v0) - 1)) if len(v0) > 1 else 0.0
                sdf = math.sqrt(sum((x - mf) ** 2 for x in vf) / max(1, len(vf) - 1)) if len(vf) > 1 else 0.0
                seed_agg[arm_prefix][sname] = {
                    "s0_mean": round(m0, 4), "s0_std": round(sd0, 4), "s0_per_seed": v0,
                    "sf_mean": round(mf, 4), "sf_std": round(sdf, 4), "sf_per_seed": vf,
                }

    # Paired bootstrap on per-task 3-seed mean accuracy (dev_grpo vs base, dev_grpo vs draft_only, draft_only vs base)
    paired_3seed = {}
    d_models = [m for m, _ in models_spec if m.startswith("draft_only_s")]
    j_models = [m for m, _ in models_spec if m.startswith("dev_grpo_s")]
    if d_models and j_models:
        for sname, keys in suite_keys.items():
            paired_3seed[sname] = {}
            for field in ("strong_turn0_pass", "strong_final_pass"):
                v_base = [1.0 if done_c[("base_1.5b", s, t)][field] else 0.0 for s, t in keys]
                v_drf = [sum(1.0 if done_c[(m, s, t)][field] else 0.0 for m in d_models) / len(d_models) for s, t in keys]
                v_dev = [sum(1.0 if done_c[(m, s, t)][field] else 0.0 for m in j_models) / len(j_models) for s, t in keys]
                paired_3seed[sname][f"dev_vs_base_{field}"] = _paired_bootstrap_ci(v_dev, v_base, n_boot=5000, seed=42)
                paired_3seed[sname][f"draft_vs_base_{field}"] = _paired_bootstrap_ci(v_drf, v_base, n_boot=5000, seed=42)
                paired_3seed[sname][f"dev_vs_draft_{field}"] = _paired_bootstrap_ci(v_dev, v_drf, n_boot=5000, seed=42)
        # GSM8K paired bootstrap
        v_gb = [1.0 if done_g[("base_1.5b", it["task_id"])]["correct"] else 0.0 for it in gsm_items]
        v_gd = [sum(1.0 if done_g[(m, it["task_id"])]["correct"] else 0.0 for m in d_models) / len(d_models) for it in gsm_items]
        v_gj = [sum(1.0 if done_g[(m, it["task_id"])]["correct"] else 0.0 for m in j_models) / len(j_models) for it in gsm_items]
        paired_3seed["gsm8k_100"] = {
            "dev_vs_base": _paired_bootstrap_ci(v_gj, v_gb, n_boot=5000, seed=42),
            "draft_vs_base": _paired_bootstrap_ci(v_gd, v_gb, n_boot=5000, seed=42),
            "dev_vs_draft": _paired_bootstrap_ci(v_gj, v_gd, n_boot=5000, seed=42),
        }

    return {"per_model": per_model, "seed_agg": seed_agg, "paired_3seed": paired_3seed,
            'uncertainty_scope': 'Task-only bootstrap conditional on these checkpoints; training-seed uncertainty is not included.',
            'budget_scope': 'Equal sampled-group limits; prompt mix, tokens, optimizer updates and time can differ.'}


def main():
    global DEFAULT_MODEL_1_5B, GSM8K_TEST_PARQUET
    p = argparse.ArgumentParser()
    p.add_argument("--stage", choices=["preflight", "all", "train_s42", "train_s43", "train_s44", "eval"], default="preflight")
    p.add_argument('--out-dir', type=Path, required=True, help='Fresh output directory, never the legacy result directory')
    p.add_argument('--checkpoint-root', type=Path, help='Optional read-only directory of existing adapters for evaluation')
    p.add_argument('--model-path', type=Path, default=Path(DEFAULT_MODEL_1_5B))
    p.add_argument('--gsm-parquet', type=Path, default=Path(GSM8K_TEST_PARQUET))
    p.add_argument('--mbpp-cache', type=Path, default=Path('/root/rivermind-data/drsi_playbook_exp/cache/mbpp_plus_splits.json'))
    p.add_argument('--he-cache', type=Path, default=Path('/root/rivermind-data/drsi_playbook_exp/cache/humaneval_plus_prepared.json'))
    p.add_argument("--max-steps", type=int, default=240)
    p.add_argument("--group-size", type=int, default=6)
    p.add_argument("--lr", type=float, default=4e-5)
    p.add_argument("--beta-kl", type=float, default=0.04)
    p.add_argument("--smoke", action="store_true")
    args = p.parse_args()
    if args.smoke and args.stage == 'eval':
        p.error('--smoke is training debugging only; it does not bound evaluation. Use an approved evaluation selection.')
    if args.max_steps < 1 or args.group_size < 2:
        p.error('Positive --max-steps and --group-size >= 2 required')
    if args.checkpoint_root is not None and (args.stage.startswith('train_') or args.stage == 'all'):
        p.error('--checkpoint-root is read-only and only valid for preflight/eval')
    args.out_dir = args.out_dir.resolve()
    args.out_dir.mkdir(parents=True, exist_ok=True)
    with audit.file_lock(args.out_dir / '.cycle2.lock'):
        run_locked(args)


def run_locked(args):
    global DEFAULT_MODEL_1_5B, GSM8K_TEST_PARQUET, GSM8K_DATASET_CACHE
    t0 = time.monotonic()
    out_dir = args.out_dir
    if not (out_dir / 'run_manifest.json').exists() and any(p.name != '.cycle2.lock' for p in out_dir.iterdir()):
        raise ValueError('Existing unbound results are preserved. Select a fresh --out-dir.')
    DEFAULT_MODEL_1_5B = str(args.model_path.resolve())
    GSM8K_TEST_PARQUET = str(args.gsm_parquet.resolve())
    GSM8K_DATASET_CACHE = str(out_dir.parent / '.cycle2_dataset_cache')
    # Existing task caches are read-only inputs; preflight never prepares data by executing canonical solutions.
    mbpp = json.loads(args.mbpp_cache.read_text(encoding='utf-8'))
    he = json.loads(args.he_cache.read_text(encoding='utf-8'))
    eval_mbpp_set = set(mbpp["splits"]["eval"])
    train_ids = sorted(tid for tid in mbpp["tasks"] if tid not in eval_mbpp_set)
    assert len(set(train_ids) & eval_mbpp_set) == 0, "MBPP leakage!"

    s1_he, s2_he = set(he["splits"]["stage1"]), set(he["splits"]["stage2"])
    blind_he_ids = sorted(tid for tid in he["tasks"] if tid not in s1_he and tid not in s2_he)
    if len(eval_mbpp_set) != 120 or len(s2_he) != 60 or len(s1_he) != 40:
        raise ValueError('Unexpected cached evaluation split; no implicit dataset rebuild is allowed')
    if s1_he & s2_he:
        raise ValueError('Overlapping HumanEval stage splits')
    assert len(blind_he_ids) == 61, f"Expected 61 untouched blind HE+ tasks, got {len(blind_he_ids)}"
    gsm_items = load_gsm8k_eval_slice(n=100, seed=42)

    input_config = {
        'protocol': 'cycle2-repaired-v1', 'scorer_version': audit.SCORER_VERSION,
        'parameters': {k: str(v.resolve()) if isinstance(v, Path) else v
                       for k, v in vars(args).items() if k != 'stage'},
        'code_sha256': {str(f.relative_to(Path(__file__).parent)): audit.sha256_file(f)
                        for f in sorted(Path(__file__).parent.rglob('*.py'))},
        'dataset_sha256': {str(f.resolve()): audit.sha256_file(f)
                           for f in (args.mbpp_cache, args.he_cache, args.gsm_parquet)},
        'model': audit.model_identity(args.model_path, out_dir.parent / '.cycle2_identity_cache'),
        'versions': {'torch': torch.__version__, 'transformers': transformers.__version__, 'peft': peft.__version__},
    }
    fingerprint = audit.bind_run(out_dir, input_config)
    run_config = {
        "cli_args": vars(args),
        "train_mbpp_count": len(train_ids),
        "eval_mbpp_count": len(eval_mbpp_set),
        "eval_he_stage2_count": len(s2_he),
        "eval_he_blind_count": len(blind_he_ids),
        "eval_gsm8k_count": len(gsm_items),
        "blind_he_ids_sha256": _sha256_obj(blind_he_ids),
        "gsm8k_ids_sha256": _sha256_obj([x["task_id"] for x in gsm_items]),
        "decoding": {"eval_rep_pen": 1.0, "train_rep_pen": 1.0, "do_sample_eval": False},
        "versions": {"torch": torch.__version__, "transformers": transformers.__version__, "peft": peft.__version__},
        'run_fingerprint': fingerprint,
        'scorer_version': audit.SCORER_VERSION,
        'budget_unit': 'sampled_groups_not_equal_flops',
    }
    run_config['cli_args'] = {k: str(v) if isinstance(v, Path) else v for k,v in vars(args).items()}
    invocation_config = out_dir / f'config_{args.stage}.json'
    audit.atomic_json(invocation_config, run_config)

    # Weight identities are separate from the shared run manifest: newly trained
    # adapters are outputs, whereas every resumed evaluation binds its exact inputs.
    checkpoint_root = args.checkpoint_root.resolve() if args.checkpoint_root else out_dir
    models_spec = [('base_1.5b', None)]
    all_train_stats, checkpoint_hashes = {}, {}
    if args.stage in ('all', 'eval') or args.checkpoint_root is not None:
        if args.stage != 'all':
            for arm in ('draft_only', 'dev_grpo'):
                for sd in (42,43,44):
                    name = f'{arm}_s{sd}'
                    ad = checkpoint_root / name / 'lora_adapter'
                    stats = json.loads((ad / 'train_stats.json').read_text(encoding='utf-8'))
                    if stats.get('arm') != arm or stats.get('seed') != sd:
                        raise ValueError(f'Checkpoint arm/seed metadata mismatch: {ad}')
                    identity = audit.model_identity(ad, out_dir.parent / '.cycle2_identity_cache') if (ad/'config.json').exists() else {
                        'path': str(ad), 'file_sha256': {f.name:audit.sha256_file(f) for f in sorted(ad.iterdir())
                            if f.is_file() and f.suffix in ('.json','.safetensors','.bin','.model','.txt')}}
                    if identity['file_sha256'].get('adapter_model.safetensors') != stats.get('adapter_safetensors_sha256'):
                        raise ValueError(f'Adapter identity mismatch: {ad}')
                    all_train_stats[name] = stats
                    checkpoint_hashes[name] = identity
                    models_spec.append((name, ad))
            audit.claim_manifest(out_dir/'evaluation_manifest.json', {
                'run_fingerprint':fingerprint,'checkpoints':checkpoint_hashes})
    if args.stage == 'preflight':
        audit.atomic_json(out_dir/'preflight.json', {
            'status':'PASS_FILES_ONLY_NO_MODEL_CALLS','run_fingerprint':fingerprint,
            'adapters_checked':len(checkpoint_hashes),'raw_legacy_outputs_recoverable':False,
            'next_action':'Researcher-approved explicit eval/train stage only; no stage is launched by preflight.'})
        print('[PREFLIGHT PASS] Files and identities checked; no model was opened.', flush=True)
        return

    pool = []
    if args.stage == 'all' or args.stage.startswith('train_'):
        pool = build_pinned_train_pool(out_dir, mbpp, train_ids[:10] if args.smoke else train_ids, seed=42)
    draft_pool = [x for x in pool if x['kind']=='draft']
    joint_pool = list(pool)

    if args.smoke and args.stage != 'eval':
        s_d = train_matched_arm(out_dir / "draft_only_s42", "draft_only", mbpp, draft_pool, seed=42, max_steps=2, group_size=4, lr=args.lr, beta_kl=args.beta_kl)
        s_j = train_matched_arm(out_dir / "dev_grpo_s42", "dev_grpo", mbpp, joint_pool, seed=42, max_steps=2, group_size=4, lr=args.lr, beta_kl=args.beta_kl)
        print("[CYCLE 2 SMOKE PASS]", json.dumps({"draft": s_d, "dev": s_j, "blind_he": len(blind_he_ids), "gsm8k": len(gsm_items)}, indent=2), flush=True)
        return

    seeds_to_run = []
    if args.stage == "all":
        seeds_to_run = [42, 43, 44]
    elif args.stage.startswith("train_s"):
        seeds_to_run = [int(args.stage.split("_s")[1])]

    train_stats = {}
    for sd in seeds_to_run:
        train_stats[f"draft_only_s{sd}"] = train_matched_arm(
            out_dir / f"draft_only_s{sd}", "draft_only", mbpp, draft_pool, seed=sd,
            max_steps=args.max_steps, group_size=args.group_size, lr=args.lr, beta_kl=args.beta_kl,
        )
        train_stats[f"dev_grpo_s{sd}"] = train_matched_arm(
            out_dir / f"dev_grpo_s{sd}", "dev_grpo", mbpp, joint_pool, seed=sd,
            max_steps=args.max_steps, group_size=args.group_size, lr=args.lr, beta_kl=args.beta_kl,
        )

    if args.stage.startswith("train_s"):
        print(f"[STAGE {args.stage} PASS]", json.dumps(train_stats, indent=2), flush=True)
        return

    if args.stage == 'all':
        # Re-enter only the evaluation branch with the same frozen run inputs.
        args.stage = 'eval'
        run_locked(args)
        return

    eval_report = evaluate_all_models(out_dir, models_spec, mbpp, he, blind_he_ids, gsm_items, max_new_tokens=512, eval_seed=42)
    summary = {
        "wall_seconds": round(time.monotonic() - t0, 2),
        'wall_seconds_scope': 'This invocation only; interrupted invocations and training are separate costs.',
        "run_config": run_config,
        "train_stats": all_train_stats,
        "eval_report": eval_report,
    }
    audit.atomic_json(out_dir/'summary.json', summary)
    print("[CYCLE 2 COMPLETE]", json.dumps({"wall_seconds": summary["wall_seconds"], "seed_agg": eval_report["seed_agg"]}, indent=2), flush=True)


if __name__ == "__main__":
    main()
