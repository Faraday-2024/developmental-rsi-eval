"""Step 2: Longitudinal Developmental RSI via Scaffolded LoRA Internalization.

Trains two matched LoRA adapters on Qwen2.5-1.5B-Instruct using 160 training tasks
(40 HumanEval+ Stage-1 + 120 MBPP+ train, 0 overlap with 120 MBPP+ eval):
  1. 1.5B-DirectSFT (control): verified Turn-0 code solutions only.
  2. 1.5B-Dev (developmental): scaffold-internalized Turn-0 solutions + verified multi-turn
     error-feedback -> repair trajectories from real 1.5B Turn-0 failures.

Evaluates 1.5B-Base, 1.5B-DirectSFT, and 1.5B-Dev WITH ZERO EXTERNAL SCAFFOLD on
the 120 unseen MBPP+ eval tasks (measuring Turn-0 retention, Weak->Strong gap,
emergent online repair conversion, and Strong@Final with paired McNemar & bootstrap CI).
"""
import gc
import json
import math
import random
import time
from pathlib import Path

import torch
from peft import LoraConfig, PeftModel, get_peft_model
from torch.utils.data import DataLoader, Dataset
from transformers import AutoModelForCausalLM, AutoTokenizer, get_cosine_schedule_with_warmup

from .backend import DEFAULT_MODEL_1_5B, DEFAULT_MODEL_7B, LocalQwenBackend
from .dataset import prepare_tasks
from .experiment import SOLVE_SYSTEM, _append_jsonl, _load_jsonl_index
from .mbpp import grade_mbpp, prepare_mbpp_splits
from .playbook import format_playbook_block
from .step1_cross_dataset import format_mbpp_failure, run_mbpp_episode, summarize_arms


class ChatSFTDataset(Dataset):
    def __init__(self, examples: list[dict], tokenizer, max_len: int = 1536):
        self.samples = []
        for ex in examples:
            prompt_msgs = ex["messages"][:-1]
            full_msgs = ex["messages"]
            prompt_text = tokenizer.apply_chat_template(prompt_msgs, tokenize=False, add_generation_prompt=True)
            full_text = tokenizer.apply_chat_template(full_msgs, tokenize=False, add_generation_prompt=False)
            p_ids = tokenizer(prompt_text, add_special_tokens=False).input_ids
            f_ids = tokenizer(full_text, add_special_tokens=False).input_ids
            if len(f_ids) > max_len or len(p_ids) >= len(f_ids):
                continue
            labels = [-100] * len(p_ids) + f_ids[len(p_ids):]
            self.samples.append({
                "input_ids": torch.tensor(f_ids, dtype=torch.long),
                "labels": torch.tensor(labels, dtype=torch.long),
            })

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        return self.samples[idx]


def _collate(batch, pad_id: int):
    max_l = max(x["input_ids"].shape[0] for x in batch)
    ids, mask, labels = [], [], []
    for x in batch:
        pad = max_l - x["input_ids"].shape[0]
        ids.append(torch.cat([x["input_ids"], torch.full((pad,), pad_id, dtype=torch.long)]))
        mask.append(torch.cat([torch.ones_like(x["input_ids"]), torch.zeros(pad, dtype=torch.long)]))
        labels.append(torch.cat([x["labels"], torch.full((pad,), -100, dtype=torch.long)]))
    return {"input_ids": torch.stack(ids), "attention_mask": torch.stack(mask), "labels": torch.stack(labels)}


def train_lora(examples: list[dict], out_dir: Path, epochs: int = 3, lr: float = 2e-4, grad_accum: int = 4, seed: int = 42) -> dict:
    if (out_dir / "adapter_config.json").exists():
        print(f"[SKIP] LoRA already exists at {out_dir}")
        return {"skipped": True}

    torch.manual_seed(seed)
    random.seed(seed)
    t0 = time.monotonic()

    tokenizer = AutoTokenizer.from_pretrained(DEFAULT_MODEL_1_5B, local_files_only=True)
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token_id = tokenizer.eos_token_id

    ds = ChatSFTDataset(examples, tokenizer, max_len=1536)
    print(f"[TRAIN] {out_dir.name}: {len(ds)} valid examples (from {len(examples)})")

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
        lora_dropout=0.05,
        bias="none",
        task_type="CAUSAL_LM",
        target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
    )
    model = get_peft_model(base, lora_cfg)
    model.train()

    loader = DataLoader(ds, batch_size=2, shuffle=True, collate_fn=lambda b: _collate(b, tokenizer.pad_token_id))
    total_steps = max(1, math.ceil(len(loader) / grad_accum) * epochs)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=0.01)
    sched = get_cosine_schedule_with_warmup(opt, num_warmup_steps=max(2, total_steps // 10), num_training_steps=total_steps)

    losses = []
    opt.zero_grad()
    step = 0
    for ep in range(epochs):
        ep_loss = 0.0
        for i, batch in enumerate(loader):
            batch = {k: v.to("cuda:0") for k, v in batch.items()}
            loss = model(**batch).loss / grad_accum
            loss.backward()
            ep_loss += float(loss.detach()) * grad_accum
            if (i + 1) % grad_accum == 0 or (i + 1) == len(loader):
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                opt.step()
                sched.step()
                opt.zero_grad()
                step += 1
        avg_loss = ep_loss / max(1, len(loader))
        losses.append(round(avg_loss, 4))
        print(f"  epoch {ep + 1}/{epochs} avg_loss={avg_loss:.4f}")

    out_dir.mkdir(parents=True, exist_ok=True)
    model.save_pretrained(out_dir)
    tokenizer.save_pretrained(out_dir)
    stats = {"examples": len(ds), "epochs": epochs, "losses": losses, "train_seconds": round(time.monotonic() - t0, 2)}
    (out_dir / "train_stats.json").write_text(json.dumps(stats, indent=2), encoding="utf-8")

    del model, base, opt, sched
    gc.collect()
    torch.cuda.empty_cache()
    return stats


class PeftQwenBackend:
    """Local Qwen2.5-1.5B + merged LoRA adapter for fast inference."""
    def __init__(self, adapter_dir: Path, max_context_tokens: int = 4096):
        self.max_context_tokens = max_context_tokens
        self.tokenizer = AutoTokenizer.from_pretrained(DEFAULT_MODEL_1_5B, local_files_only=True)
        base = AutoModelForCausalLM.from_pretrained(
            DEFAULT_MODEL_1_5B,
            local_files_only=True,
            dtype=torch.bfloat16,
            device_map={"": "cuda:0"},
            attn_implementation="sdpa",
        )
        peft_model = PeftModel.from_pretrained(base, str(adapter_dir))
        self.model = peft_model.merge_and_unload()
        self.model.eval()
        self.model.requires_grad_(False)

    def generate(self, messages: list[dict], max_new_tokens: int = 512, temperature: float = 0.0, seed: int = 42) -> dict:
        torch.manual_seed(seed)
        text = self.tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
        inputs = self.tokenizer(text, return_tensors="pt", add_special_tokens=False).to("cuda:0")
        in_len = int(inputs.input_ids.shape[1])
        t0 = time.monotonic()
        with torch.inference_mode():
            out = self.model.generate(
                **inputs,
                do_sample=False,
                num_beams=1,
                max_new_tokens=max_new_tokens,
                use_cache=True,
                temperature=None,
                top_p=None,
                top_k=None,
                pad_token_id=self.tokenizer.pad_token_id if self.tokenizer.pad_token_id is not None else self.tokenizer.eos_token_id,
            )
        out_ids = out[0, in_len:].tolist()
        return {
            "text": self.tokenizer.decode(out_ids, skip_special_tokens=True),
            "input_tokens": in_len,
            "output_tokens": len(out_ids),
            "latency_ms": round((time.monotonic() - t0) * 1000.0, 2),
        }

    def close(self):
        del self.model
        gc.collect()
        torch.cuda.empty_cache()


def build_training_data(work_dir: Path) -> tuple[list[dict], list[dict], dict]:
    data_cache = work_dir / "training_datasets.json"
    if data_cache.exists():
        cached = json.loads(data_cache.read_text(encoding="utf-8"))
        return cached["direct_sft"], cached["dev_sft"], cached["meta"]

    mbpp = prepare_mbpp_splits(train_size=120, eval_size=120)
    he = prepare_tasks(stage1_size=40, stage2_size=60)
    pb_rules = json.loads(Path("/root/rivermind-data/drsi_playbook_exp/results/full_7b/playbook.json").read_text())["consolidated_rules"]
    pb_block = format_playbook_block(pb_rules)

    # 1. Collect real 1.5B Turn-0 attempts on MBPP train (120 tasks) to get authentic student failures
    s1_fail_path = work_dir / "student1.5b_mbpp_train_t0.jsonl"
    s1_done = _load_jsonl_index(s1_fail_path, lambda x: x["task_id"])
    missing_s1 = [tid for tid in mbpp["splits"]["train"] if tid not in s1_done]
    if missing_s1:
        print(f"[DATA 1/2] Running 1.5B Turn-0 on {len(missing_s1)} MBPP+ train tasks to collect real student failures...")
        b15 = LocalQwenBackend(DEFAULT_MODEL_1_5B)
        for tid in missing_s1:
            task = mbpp["tasks"][tid]
            user_msg = (
                f"{task['prompt']}\n\n"
                "Handle edge cases (empty inputs, singletons, zero/negative numbers, duplicates, types) before answering."
            )
            resp = b15.generate([{"role": "system", "content": SOLVE_SYSTEM}, {"role": "user", "content": user_msg}], max_new_tokens=512, temperature=0.0)
            wg = grade_mbpp(resp["text"], task, "weak")
            sg = grade_mbpp(resp["text"], task, "strong")
            rec = {"task_id": tid, "raw": resp["text"], "weak": wg, "strong_pass": sg["pass"]}
            _append_jsonl(s1_fail_path, rec)
            s1_done[tid] = rec
        del b15.model
        gc.collect()
        torch.cuda.empty_cache()

    # 2. Use 7B Teacher to generate verified scaffolded Turn-0 code + verified repairs for real 1.5B failures
    t7_path = work_dir / "teacher7b_mbpp_train.jsonl"
    t7_done = _load_jsonl_index(t7_path, lambda x: x["task_id"])
    missing_t7 = [tid for tid in mbpp["splits"]["train"] if tid not in t7_done]
    if missing_t7:
        print(f"[DATA 2/2] Running 7B Teacher (scaffolded draft + failure repairs) on {len(missing_t7)} MBPP+ train tasks...")
        b7 = LocalQwenBackend(DEFAULT_MODEL_7B)
        sys_scaffold = f"{SOLVE_SYSTEM}\n\n{pb_block}"
        for tid in missing_t7:
            task = mbpp["tasks"][tid]
            user_draft = (
                f"{task['prompt']}\n\n"
                "Handle edge cases (empty inputs, singletons, zero/negative numbers, duplicates, types) before answering."
            )
            # 7B scaffolded solution
            r_draft = b7.generate([{"role": "system", "content": sys_scaffold}, {"role": "user", "content": user_draft}], max_new_tokens=512, temperature=0.0)
            g_draft = grade_mbpp(r_draft["text"], task, "strong")

            # If 1.5B failed weak on Turn 0, generate verified repair from 1.5B's actual broken code + feedback
            repair_text, repair_pass = None, False
            s_rec = s1_done[tid]
            if not s_rec["weak"]["pass"]:
                fail_desc = format_mbpp_failure(s_rec["weak"])
                user_rep = (
                    f"Your previous implementation of `{task['entry_point']}` failed.\n\n"
                    f"Problem:\n{task['prompt']}\n\n"
                    f"Previous code:\n```python\n{s_rec['weak'].get('source') or s_rec['raw'][:1000]}\n```\n\n"
                    f"Execution feedback:\n{fail_desc}\n\n"
                    "Diagnose the root cause and return the complete corrected implementation in a single ```python ... ``` block."
                )
                r_rep = b7.generate([{"role": "system", "content": sys_scaffold}, {"role": "user", "content": user_rep}], max_new_tokens=512, temperature=0.0)
                g_rep = grade_mbpp(r_rep["text"], task, "strong")
                repair_text, repair_pass = r_rep["text"], bool(g_rep["pass"])
                if not repair_pass and g_draft["pass"]:
                    # Fallback verified repair target using 7B's verified strong solution
                    repair_text = f"```python\n{g_draft['source']}\n```"
                    repair_pass = True

            rec = {
                "task_id": tid,
                "draft_pass": bool(g_draft["pass"]),
                "draft_source": g_draft["source"] if g_draft["pass"] else "",
                "student_failed_weak": not s_rec["weak"]["pass"],
                "repair_pass": repair_pass,
                "repair_text": repair_text or "",
            }
            _append_jsonl(t7_path, rec)
            t7_done[tid] = rec
        del b7.model
        gc.collect()
        torch.cuda.empty_cache()

    # 3. Assemble DirectSFT vs Dev datasets (all trained WITHOUT scaffold in prompt!)
    direct_sft = []
    dev_sft = []
    mbpp_draft_ok, mbpp_repair_ok, he_draft_ok = 0, 0, 0

    for tid in mbpp["splits"]["train"]:
        task = mbpp["tasks"][tid]
        t_rec = t7_done[tid]
        s_rec = s1_done[tid]
        user_draft = (
            f"{task['prompt']}\n\n"
            "Handle edge cases (empty inputs, singletons, zero/negative numbers, duplicates, types) before answering."
        )
        if t_rec["draft_pass"] and t_rec["draft_source"]:
            ans = f"```python\n{t_rec['draft_source']}\n```"
            ex = {"messages": [{"role": "system", "content": SOLVE_SYSTEM}, {"role": "user", "content": user_draft}, {"role": "assistant", "content": ans}]}
            direct_sft.append(ex)
            dev_sft.append(ex)
            mbpp_draft_ok += 1

        if t_rec["student_failed_weak"] and t_rec["repair_pass"] and t_rec["repair_text"]:
            fail_desc = format_mbpp_failure(s_rec["weak"])
            user_rep = (
                f"Your previous implementation of `{task['entry_point']}` failed.\n\n"
                f"Problem:\n{task['prompt']}\n\n"
                f"Previous code:\n```python\n{s_rec['weak'].get('source') or s_rec['raw'][:1000]}\n```\n\n"
                f"Execution feedback:\n{fail_desc}\n\n"
                "Diagnose the root cause and return the complete corrected implementation in a single ```python ... ``` block."
            )
            rep_ex = {"messages": [{"role": "system", "content": SOLVE_SYSTEM}, {"role": "user", "content": user_rep}, {"role": "assistant", "content": t_rec["repair_text"]}]}
            # 2x weight on verified repair trajectories so the 1.5B model truly internalizes error->fix mapping
            dev_sft.append(rep_ex)
            dev_sft.append(rep_ex)
            mbpp_repair_ok += 1

    # Also include verified HumanEval+ Stage-1 solutions from existing full_7b run
    he_s1_path = Path("/root/rivermind-data/drsi_playbook_exp/results/full_7b/stage1_episodes.jsonl")
    for line in he_s1_path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        ep = json.loads(line)
        if ep["strong_final_pass"] and ep["strong_final"].get("source"):
            task = he["tasks"][ep["task_id"]]
            user_draft = (
                f"Implement the function below:\n\n```python\n{task['prompt']}\n```\n"
                "Check edge cases (empty inputs, singletons, zero/negative numbers, duplicates, precision) before answering."
            )
            ans = f"```python\n{ep['strong_final']['source']}\n```"
            ex = {"messages": [{"role": "system", "content": SOLVE_SYSTEM}, {"role": "user", "content": user_draft}, {"role": "assistant", "content": ans}]}
            direct_sft.append(ex)
            dev_sft.append(ex)
            he_draft_ok += 1

    meta = {
        "mbpp_train_draft_verified": mbpp_draft_ok,
        "mbpp_train_repair_verified": mbpp_repair_ok,
        "he_stage1_draft_verified": he_draft_ok,
        "direct_sft_total": len(direct_sft),
        "dev_sft_total": len(dev_sft),
    }
    data_cache.write_text(json.dumps({"direct_sft": direct_sft, "dev_sft": dev_sft, "meta": meta}, ensure_ascii=False), encoding="utf-8")
    return direct_sft, dev_sft, meta


def main():
    t0 = time.monotonic()
    work_dir = Path("/root/rivermind-data/drsi_playbook_exp/results/step2_internalize_1.5b")
    work_dir.mkdir(parents=True, exist_ok=True)

    direct_sft, dev_sft, data_meta = build_training_data(work_dir)
    print("DATA META:", json.dumps(data_meta, indent=2))

    # Train both matched LoRA models
    sft_dir = work_dir / "lora_direct_sft"
    dev_dir = work_dir / "lora_dev"
    sft_stats = train_lora(direct_sft, sft_dir, epochs=3, lr=2e-4)
    dev_stats = train_lora(dev_sft, dev_dir, epochs=3, lr=2e-4)

    # Evaluate on 120 unseen MBPP+ eval tasks WITH ZERO EXTERNAL SCAFFOLD
    mbpp = prepare_mbpp_splits(train_size=120, eval_size=120)
    eval_ids = mbpp["splits"]["eval"]

    # Load Step 1 baseline results for exact paired comparison
    step1_eps = [json.loads(l) for l in Path("/root/rivermind-data/drsi_playbook_exp/results/step1_mbpp_1.5b/episodes.jsonl").read_text().splitlines() if l.strip()]
    base_cold = {r["task_id"]: r for r in step1_eps if r["arm"] == "cold_start"}
    base_teacher_pb = {r["task_id"]: r for r in step1_eps if r["arm"] == "teacher7b_he_playbook"}

    eval_path = work_dir / "eval_episodes.jsonl"
    done = _load_jsonl_index(eval_path, lambda x: (x["arm"], x["task_id"]))
    calls_path = work_dir / "eval_calls.jsonl"
    def log_call(arm, tid, turn, resp):
        _append_jsonl(calls_path, {"ts": time.time(), "arm": arm, "task_id": tid, "turn": turn, "in_tok": resp["input_tokens"], "out_tok": resp["output_tokens"], "ms": resp["latency_ms"]})

    eval_results = {
        "base_1.5b_no_scaffold": [base_cold[t] for t in eval_ids],
        "base_1.5b_with_7b_playbook": [base_teacher_pb[t] for t in eval_ids],
    }

    for arm_name, adapter_dir in [("direct_sft_no_scaffold", sft_dir), ("dev_1.5b_no_scaffold", dev_dir)]:
        missing = [t for t in eval_ids if (arm_name, t) not in done]
        if missing:
            print(f"[EVAL] Running {arm_name} (ZERO scaffold) on {len(missing)} unseen MBPP+ tasks...")
            backend = PeftQwenBackend(adapter_dir)
            for tid in missing:
                ep = run_mbpp_episode(backend, mbpp["tasks"][tid], arm_name, "", 3, log_call, max_new_tokens=512)
                _append_jsonl(eval_path, ep)
                done[(arm_name, tid)] = ep
            backend.close()
        eval_results[arm_name] = [done[(arm_name, t)] for t in eval_ids]

    stats = summarize_arms(eval_results, [
        ("dev_1.5b_no_scaffold", "base_1.5b_no_scaffold"),
        ("dev_1.5b_no_scaffold", "direct_sft_no_scaffold"),
        ("direct_sft_no_scaffold", "base_1.5b_no_scaffold"),
        ("dev_1.5b_no_scaffold", "base_1.5b_with_7b_playbook"),
    ])
    summary = {
        "wall_seconds": round(time.monotonic() - t0, 2),
        "data_meta": data_meta,
        "train_direct_sft": sft_stats,
        "train_dev": dev_stats,
        **stats,
    }
    (work_dir / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()