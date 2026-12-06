"""Step 3: Autonomous KL-Anchored On-Policy Repair & Draft GRPO for Developmental RSI.

Key design:
  - Uses ALL 221 verified MBPP+ non-eval tasks (strictly disjoint from 120 MBPP+ eval & 60 HumanEval+ Stage-2).
  - Directly targets the empirically discovered 79.1% verbatim self-copy collapse in Qwen2.5-1.5B-Instruct:
      * Repair prompt allows a brief 2-sentence Diagnosis BEFORE the corrected Python code block.
      * Verifiable reward penalizes verbatim self-copy (-0.5) and rewards weak/strong fixes (+0.5 / +1.0).
      * Unbiased Schulman KL penalty (beta=0.04) via PEFT disable_adapter() prevents SFT-style forgetting.
      * Joint on-policy Turn-0 GRPO + Repair GRPO on hard/failed training tasks (G=6 batched rollouts).
  - Strict controls evaluated with ZERO external scaffold on BOTH:
      1. MBPP+ eval (n=120, in-domain held-out)
      2. HumanEval+ Stage-2 (n=60, out-of-domain cross-benchmark transfer!)
    comparing frozen `base_1.5b_diag` vs trained `dev_grpo_1.5b` (identical prompt format!).
"""
import argparse
import gc
import json
import math
import random
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import torch
import torch.nn.functional as F
from peft import LoraConfig, PeftModel, get_peft_model
from transformers import AutoModelForCausalLM, AutoTokenizer

from .backend import DEFAULT_MODEL_1_5B
from .dataset import prepare_tasks
from .experiment import SOLVE_SYSTEM, _append_jsonl, _load_jsonl_index
from .mbpp import grade_mbpp, prepare_mbpp_splits
from .playbook import format_failure_summary
from .sandbox import grade_solution
from .step1_cross_dataset import format_mbpp_failure, summarize_arms

REPAIR_SYSTEM = (
    "You are an expert Python debugger. When given a failed implementation and its execution error, "
    "NEVER copy the previous code unchanged. First write a concise 2-sentence 'Diagnosis:' explaining "
    "the exact logical or boundary bug shown by the failing test, then output the complete fixed "
    "implementation inside a single ```python ... ``` code block."
)


def make_mbpp_draft_msgs(task: dict) -> list[dict]:
    return [
        {"role": "system", "content": SOLVE_SYSTEM},
        {
            "role": "user",
            "content": (
                f"{task['prompt']}\n\n"
                "Handle edge cases (empty inputs, singletons, zero/negative numbers, duplicates, types) before answering."
            ),
        },
    ]


def make_mbpp_repair_msgs(task: dict, prev_code: str, fail_desc: str) -> list[dict]:
    return [
        {"role": "system", "content": REPAIR_SYSTEM},
        {
            "role": "user",
            "content": (
                f"Your previous implementation of `{task['entry_point']}` failed.\n\n"
                f"Problem:\n{task['prompt']}\n\n"
                f"Previous code (BUGGY - must be modified):\n```python\n{prev_code}\n```\n\n"
                f"Execution feedback:\n{fail_desc}\n\n"
                "Write a brief Diagnosis of why the previous code failed, then provide the corrected function in a ```python ... ``` block."
            ),
        },
    ]


def make_he_draft_msgs(task: dict) -> list[dict]:
    return [
        {"role": "system", "content": SOLVE_SYSTEM},
        {
            "role": "user",
            "content": (
                f"Implement the function below:\n\n```python\n{task['prompt']}\n```\n"
                "Check edge cases (empty inputs, singletons, zero/negative numbers, duplicates, precision) before answering."
            ),
        },
    ]


def make_he_repair_msgs(task: dict, prev_code: str, fail_desc: str) -> list[dict]:
    return [
        {"role": "system", "content": REPAIR_SYSTEM},
        {
            "role": "user",
            "content": (
                f"Your previous implementation of `{task['entry_point']}` failed.\n\n"
                f"Problem specification:\n```python\n{task['prompt']}\n```\n\n"
                f"Previous code (BUGGY - must be modified):\n```python\n{prev_code}\n```\n\n"
                f"Execution feedback:\n{fail_desc}\n\n"
                "Write a brief Diagnosis of why the previous code failed, then provide the corrected function in a ```python ... ``` block."
            ),
        },
    ]


def compute_reward(raw_text: str, task: dict, prev_source: str | None) -> tuple[float, dict]:
    wg = grade_mbpp(raw_text, task, "weak")
    src = wg.get("source", "")
    if wg["status"] == "EXTRACTION_ERROR" or not src:
        return -0.5, {"weak_pass": False, "strong_pass": False, "copied": False, "status": "EXTRACTION_ERROR"}
    if prev_source is not None and src.strip() == prev_source.strip():
        return -0.5, {"weak_pass": False, "strong_pass": False, "copied": True, "status": "VERBATIM_COPY"}
    if wg["pass"]:
        sg = grade_mbpp(raw_text, task, "strong")
        if sg["pass"]:
            return 1.0, {"weak_pass": True, "strong_pass": True, "copied": False, "status": "STRONG_PASS"}
        return 0.5, {"weak_pass": True, "strong_pass": False, "copied": False, "status": "WEAK_ONLY"}
    frac = wg["passed_tests"] / max(1, wg["total_tests"])
    return round(0.2 * frac, 4), {"weak_pass": False, "strong_pass": False, "copied": False, "status": wg["status"]}


def _seq_token_logprobs(model, full_ids: torch.Tensor, prompt_len: int) -> torch.Tensor:
    logits = model(input_ids=full_ids).logits
    shift_logits = logits[:, prompt_len - 1:-1, :]
    shift_labels = full_ids[:, prompt_len:]
    log_probs = F.log_softmax(shift_logits.float(), dim=-1)
    return log_probs.gather(-1, shift_labels.unsqueeze(-1)).squeeze(-1).squeeze(0)


def generate_batch(model, tokenizer, prompt_text: str, group_size: int, max_new_tokens: int = 448, temperature: float = 0.8) -> tuple[list[int], list[list[int]], list[str]]:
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
            max_new_tokens=max_new_tokens,
            use_cache=True,
            pad_token_id=pad_id,
        )
    comp_ids_list, texts = [], []
    p_len = len(prompt_ids)
    for i in range(group_size):
        seq = out[i, p_len:].tolist()
        if eos_id in seq:
            seq = seq[:seq.index(eos_id) + 1]
        comp_ids_list.append(seq)
        texts.append(tokenizer.decode(seq, skip_special_tokens=True))
    return prompt_ids, comp_ids_list, texts


def generate_greedy(model, tokenizer, messages: list[dict], max_new_tokens: int = 512) -> dict:
    text = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    inputs = tokenizer(text, return_tensors="pt", add_special_tokens=False).to("cuda:0")
    in_len = int(inputs.input_ids.shape[1])
    eos_id = tokenizer.eos_token_id
    pad_id = tokenizer.pad_token_id if tokenizer.pad_token_id is not None else eos_id
    t0 = time.monotonic()
    with torch.inference_mode():
        out = model.generate(
            **inputs,
            do_sample=False,
            num_beams=1,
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


def build_grpo_prompt_pool(work_dir: Path, mbpp: dict) -> list[dict]:
    pool_path = work_dir / "grpo_prompt_pool.json"
    if pool_path.exists():
        return json.loads(pool_path.read_text(encoding="utf-8"))

    eval_set = set(mbpp["splits"]["eval"])
    train_ids = sorted(tid for tid in mbpp["tasks"] if tid not in eval_set)
    print(f"[POOL] Collecting base 1.5B Turn-0 outcomes across ALL {len(train_ids)} non-eval MBPP+ tasks...", flush=True)

    existing = {}
    step2_t0 = Path("/root/rivermind-data/drsi_playbook_exp/results/step2_internalize_1.5b/student1.5b_mbpp_train_t0.jsonl")
    if step2_t0.exists():
        for line in step2_t0.read_text(encoding="utf-8").splitlines():
            if line.strip():
                r = json.loads(line)
                existing[r["task_id"]] = r

    missing = [tid for tid in train_ids if tid not in existing]
    if missing:
        tokenizer = AutoTokenizer.from_pretrained(DEFAULT_MODEL_1_5B, local_files_only=True)
        model = AutoModelForCausalLM.from_pretrained(
            DEFAULT_MODEL_1_5B, local_files_only=True, dtype=torch.bfloat16,
            device_map={"": "cuda:0"}, attn_implementation="sdpa",
        )
        model.eval()
        for tid in missing:
            task = mbpp["tasks"][tid]
            resp = generate_greedy(model, tokenizer, make_mbpp_draft_msgs(task), max_new_tokens=512)
            wg = grade_mbpp(resp["text"], task, "weak")
            sg = grade_mbpp(resp["text"], task, "strong") if wg["pass"] else {"pass": False}
            existing[tid] = {"task_id": tid, "raw": resp["text"], "weak": wg, "strong_pass": bool(sg["pass"])}
        del model
        gc.collect()
        torch.cuda.empty_cache()

    pool = []
    n_repair, n_draft = 0, 0
    for tid in train_ids:
        task = mbpp["tasks"][tid]
        rec = existing[tid]
        if not rec["strong_pass"]:
            pool.append({"kind": "draft", "task_id": tid, "messages": make_mbpp_draft_msgs(task), "prev_source": None})
            n_draft += 1
        if not rec["weak"]["pass"]:
            wg_fresh = grade_mbpp(rec["raw"], task, "weak")
            prev_code = wg_fresh.get("source") or rec["raw"][:900]
            fail_desc = format_mbpp_failure(wg_fresh)
            pool.append({
                "kind": "repair",
                "task_id": tid,
                "messages": make_mbpp_repair_msgs(task, prev_code, fail_desc),
                "prev_source": wg_fresh.get("source") or "",
            })
            n_repair += 1

    print(f"[POOL] Built {len(pool)} GRPO prompts ({n_draft} hard draft + {n_repair} real failure repair) from {len(train_ids)} tasks", flush=True)
    pool_path.write_text(json.dumps(pool, ensure_ascii=False), encoding="utf-8")
    return pool


def train_kl_grpo(work_dir: Path, mbpp: dict, pool: list[dict], epochs: int = 2, group_size: int = 6, lr: float = 3e-5, beta_kl: float = 0.04, max_steps: int = 0) -> dict:
    adapter_dir = work_dir / "lora_dev_grpo"
    if (adapter_dir / "adapter_config.json").exists() and max_steps == 0:
        print(f"[SKIP] GRPO adapter already exists at {adapter_dir}", flush=True)
        return json.loads((adapter_dir / "train_stats.json").read_text(encoding="utf-8"))

    t0 = time.monotonic()
    torch.manual_seed(42)
    random.seed(42)

    tokenizer = AutoTokenizer.from_pretrained(DEFAULT_MODEL_1_5B, local_files_only=True)
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token_id = tokenizer.eos_token_id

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

    log_path = work_dir / "grpo_steps.jsonl"
    executor = ThreadPoolExecutor(max_workers=group_size)
    total_updates, skipped_zero_var = 0, 0
    step_idx = 0
    copy_rates, repair_pass_rates, draft_pass_rates, kl_vals = [], [], [], []

    for ep in range(epochs):
        items = list(pool)
        random.Random(42 + ep).shuffle(items)
        for item in items:
            if max_steps > 0 and step_idx >= max_steps:
                break
            step_idx += 1
            task = mbpp["tasks"][item["task_id"]]
            prompt_text = tokenizer.apply_chat_template(item["messages"], tokenize=False, add_generation_prompt=True)

            model.eval()
            prompt_ids, comp_ids_list, texts = generate_batch(model, tokenizer, prompt_text, group_size=group_size, max_new_tokens=448, temperature=0.8)

            futs = [executor.submit(compute_reward, txt, task, item["prev_source"]) for txt in texts]
            graded = [f.result() for f in futs]
            rewards = [g[0] for g in graded]
            infos = [g[1] for g in graded]

            if item["kind"] == "repair":
                copy_rates.append(sum(1 for x in infos if x["copied"]) / group_size)
                repair_pass_rates.append(sum(1 for x in infos if x["strong_pass"]) / group_size)
            else:
                draft_pass_rates.append(sum(1 for x in infos if x["strong_pass"]) / group_size)

            mean_r = sum(rewards) / group_size
            var_r = sum((r - mean_r) ** 2 for r in rewards) / group_size
            std_r = math.sqrt(var_r)

            if std_r < 1e-5:
                skipped_zero_var += 1
                _append_jsonl(log_path, {"step": step_idx, "ep": ep, "kind": item["kind"], "tid": item["task_id"], "mean_r": round(mean_r, 3), "updated": False})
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
                _append_jsonl(log_path, {
                    "step": step_idx, "ep": ep, "kind": item["kind"], "tid": item["task_id"],
                    "mean_r": round(mean_r, 3), "std_r": round(std_r, 3), "kl": round(avg_kl, 4),
                    "strong_hits": sum(1 for x in infos if x["strong_pass"]),
                    "copies": sum(1 for x in infos if x["copied"]),
                    "updated": True,
                })
                if total_updates % 15 == 0:
                    r_win = sum(repair_pass_rates[-20:]) / max(1, len(repair_pass_rates[-20:]))
                    c_win = sum(copy_rates[-20:]) / max(1, len(copy_rates[-20:]))
                    d_win = sum(draft_pass_rates[-20:]) / max(1, len(draft_pass_rates[-20:]))
                    print(f"  [GRPO ep={ep+1} step={step_idx}/{len(pool)*epochs} upd={total_updates}] repair_strong={r_win:.2%} copy_rate={c_win:.2%} draft_strong={d_win:.2%} kl={avg_kl:.4f}", flush=True)
        if max_steps > 0 and step_idx >= max_steps:
            break

    executor.shutdown(wait=False)
    if max_steps == 0:
        adapter_dir.mkdir(parents=True, exist_ok=True)
        model.save_pretrained(adapter_dir)
        tokenizer.save_pretrained(adapter_dir)
    stats = {
        "total_steps": step_idx,
        "total_updates": total_updates,
        "skipped_zero_var": skipped_zero_var,
        "mean_kl": round(sum(kl_vals) / max(1, len(kl_vals)), 5),
        "final_20_repair_strong_rate": round(sum(repair_pass_rates[-20:]) / max(1, len(repair_pass_rates[-20:])), 4),
        "final_20_copy_rate": round(sum(copy_rates[-20:]) / max(1, len(copy_rates[-20:])), 4),
        "train_seconds": round(time.monotonic() - t0, 2),
    }
    if max_steps == 0:
        (adapter_dir / "train_stats.json").write_text(json.dumps(stats, indent=2), encoding="utf-8")
    del model, base, opt
    gc.collect()
    torch.cuda.empty_cache()
    return stats


def eval_model_dual_benchmarks(work_dir: Path, arm_name: str, adapter_dir: Path | None, mbpp: dict, he: dict) -> tuple[list[dict], list[dict]]:
    mbpp_ep_path = work_dir / "eval_mbpp_episodes.jsonl"
    he_ep_path = work_dir / "eval_he_episodes.jsonl"
    done_m = _load_jsonl_index(mbpp_ep_path, lambda x: (x["arm"], x["task_id"]))
    done_h = _load_jsonl_index(he_ep_path, lambda x: (x["arm"], x["task_id"]))

    mbpp_ids = mbpp["splits"]["eval"]
    he_ids = he["splits"]["stage2"]
    miss_m = [t for t in mbpp_ids if (arm_name, t) not in done_m]
    miss_h = [t for t in he_ids if (arm_name, t) not in done_h]

    if miss_m or miss_h:
        print(f"[EVAL {arm_name}] missing MBPP+={len(miss_m)}, HumanEval+={len(miss_h)}...", flush=True)
        tokenizer = AutoTokenizer.from_pretrained(DEFAULT_MODEL_1_5B, local_files_only=True)
        base = AutoModelForCausalLM.from_pretrained(
            DEFAULT_MODEL_1_5B, local_files_only=True, dtype=torch.bfloat16,
            device_map={"": "cuda:0"}, attn_implementation="sdpa",
        )
        if adapter_dir is not None:
            model = PeftModel.from_pretrained(base, str(adapter_dir)).merge_and_unload()
        else:
            model = base
        model.eval()
        model.requires_grad_(False)

        for tid in miss_m:
            task = mbpp["tasks"][tid]
            turns = []
            for turn_idx in range(3):
                if turn_idx == 0:
                    msgs = make_mbpp_draft_msgs(task)
                else:
                    prev = turns[-1]["weak"]
                    msgs = make_mbpp_repair_msgs(task, prev.get("source") or turns[-1]["raw"][:900], format_mbpp_failure(prev))
                resp = generate_greedy(model, tokenizer, msgs, max_new_tokens=512)
                wg = grade_mbpp(resp["text"], task, "weak")
                turns.append({"turn": turn_idx, "raw": resp["text"], "input_tokens": resp["input_tokens"], "output_tokens": resp["output_tokens"], "latency_ms": resp["latency_ms"], "weak": wg})
                if wg["pass"]:
                    break
            sf = grade_mbpp(turns[-1]["raw"], task, "strong")
            s0 = sf if len(turns) == 1 else grade_mbpp(turns[0]["raw"], task, "strong")
            copied = len(turns) > 1 and bool(turns[0]["weak"].get("source")) and turns[0]["weak"].get("source") == turns[1]["weak"].get("source")
            ep = {
                "arm": arm_name, "task_id": tid, "turns_used": len(turns), "copied_t0_t1": copied,
                "weak_turn0_pass": bool(turns[0]["weak"]["pass"]), "weak_final_pass": bool(turns[-1]["weak"]["pass"]),
                "strong_turn0_pass": bool(s0["pass"]), "strong_final_pass": bool(sf["pass"]),
                "turns": turns, "strong_final": sf,
            }
            _append_jsonl(mbpp_ep_path, ep)
            done_m[(arm_name, tid)] = ep

        for tid in miss_h:
            task = he["tasks"][tid]
            turns = []
            for turn_idx in range(3):
                if turn_idx == 0:
                    msgs = make_he_draft_msgs(task)
                else:
                    prev = turns[-1]["weak"]
                    msgs = make_he_repair_msgs(task, prev.get("source") or turns[-1]["raw"][:900], format_failure_summary(prev))
                resp = generate_greedy(model, tokenizer, msgs, max_new_tokens=512)
                wg = grade_solution(resp["text"], task, "weak")
                turns.append({"turn": turn_idx, "raw": resp["text"], "input_tokens": resp["input_tokens"], "output_tokens": resp["output_tokens"], "latency_ms": resp["latency_ms"], "weak": wg})
                if wg["pass"]:
                    break
            sf = grade_solution(turns[-1]["raw"], task, "strong")
            s0 = sf if len(turns) == 1 else grade_solution(turns[0]["raw"], task, "strong")
            copied = len(turns) > 1 and bool(turns[0]["weak"].get("source")) and turns[0]["weak"].get("source") == turns[1]["weak"].get("source")
            ep = {
                "arm": arm_name, "task_id": tid, "turns_used": len(turns), "copied_t0_t1": copied,
                "weak_turn0_pass": bool(turns[0]["weak"]["pass"]), "weak_final_pass": bool(turns[-1]["weak"]["pass"]),
                "strong_turn0_pass": bool(s0["pass"]), "strong_final_pass": bool(sf["pass"]),
                "turns": turns, "strong_final": sf,
            }
            _append_jsonl(he_ep_path, ep)
            done_h[(arm_name, tid)] = ep

        del model
        gc.collect()
        torch.cuda.empty_cache()

    return [done_m[(arm_name, t)] for t in mbpp_ids], [done_h[(arm_name, t)] for t in he_ids]


def enrich_copy_rate(arm_summary: dict, arms_eps: dict[str, list[dict]]) -> None:
    for name, eps in arms_eps.items():
        failed_t0 = [e for e in eps if not e["weak_turn0_pass"]]
        copied = sum(1 for e in failed_t0 if e.get("copied_t0_t1"))
        arm_summary[name]["self_copy_rate"] = round(copied / len(failed_t0), 4) if failed_t0 else 0.0
        arm_summary[name]["self_copy_counts"] = f"{copied}/{len(failed_t0)}"


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--epochs", type=int, default=2)
    p.add_argument("--group-size", type=int, default=6)
    p.add_argument("--lr", type=float, default=3e-5)
    p.add_argument("--beta-kl", type=float, default=0.04)
    p.add_argument("--max-steps", type=int, default=0)
    args = p.parse_args()

    t0 = time.monotonic()
    work_dir = Path("/root/rivermind-data/drsi_playbook_exp/results/step3_kl_grpo_1.5b")
    work_dir.mkdir(parents=True, exist_ok=True)

    mbpp = prepare_mbpp_splits(train_size=120, eval_size=120)
    he = prepare_tasks(stage1_size=40, stage2_size=60)

    pool = build_grpo_prompt_pool(work_dir, mbpp)
    train_stats = train_kl_grpo(work_dir, mbpp, pool, epochs=args.epochs, group_size=args.group_size, lr=args.lr, beta_kl=args.beta_kl, max_steps=args.max_steps)
    print("TRAIN STATS:", json.dumps(train_stats, indent=2), flush=True)

    if args.max_steps > 0:
        print("SMOKE TEST COMPLETE", flush=True)
        return

    base_m, base_h = eval_model_dual_benchmarks(work_dir, "base_1.5b_diag", None, mbpp, he)
    dev_m, dev_h = eval_model_dual_benchmarks(work_dir, "dev_grpo_1.5b", work_dir / "lora_dev_grpo", mbpp, he)

    m_arms = {"base_1.5b_diag": base_m, "dev_grpo_1.5b": dev_m}
    h_arms = {"base_1.5b_diag": base_h, "dev_grpo_1.5b": dev_h}
    m_stats = summarize_arms(m_arms, [("dev_grpo_1.5b", "base_1.5b_diag")])
    h_stats = summarize_arms(h_arms, [("dev_grpo_1.5b", "base_1.5b_diag")])
    enrich_copy_rate(m_stats["arm_summary"], m_arms)
    enrich_copy_rate(h_stats["arm_summary"], h_arms)

    comb_arms = {"base_1.5b_diag": base_m + base_h, "dev_grpo_1.5b": dev_m + dev_h}
    comb_stats = summarize_arms(comb_arms, [("dev_grpo_1.5b", "base_1.5b_diag")])
    enrich_copy_rate(comb_stats["arm_summary"], comb_arms)

    summary = {
        "wall_seconds": round(time.monotonic() - t0, 2),
        "train_stats": train_stats,
        "mbpp_eval_120": m_stats,
        "humaneval_ood_60": h_stats,
        "combined_180": comb_stats,
    }
    (work_dir / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2), flush=True)


if __name__ == "__main__":
    main()
