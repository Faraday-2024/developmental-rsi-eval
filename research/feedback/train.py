"""Train three LoRA arms and score the shared base on synthetic threshold tasks."""

import os
import gc
import json
import math
import time
import random
import hashlib
import datetime
import numpy as np
import torch
import torch.nn.functional as F
from transformers import AutoModelForCausalLM, AutoTokenizer
from peft import LoraConfig, get_peft_model

WORK_DIR = os.environ.get("Q24_WORK_DIR", os.path.dirname(os.path.abspath(__file__)))
DATA_DIR = os.path.join(WORK_DIR, "data")
OUT_DIR = os.path.join(WORK_DIR, "outputs")
MODEL_DIR = os.environ.get("Q24_MODEL_DIR")

SEEDS = [42, 43, 44]
ARMS = [
    ("Feedback_ICL", "train_feedback.jsonl"),
    ("Shuffled_Hist", "train_shuffled.jsonl"),
    ("Clean_NoHist", "train_clean_nohist.jsonl"),
]

BATCH_SIZE = 16
EVAL_BATCH_SIZE = 64
LR = 2e-4
WEIGHT_DECAY = 0.01
WARMUP_STEPS = 30
LORA_R = 16
LORA_ALPHA = 32
LORA_DROPOUT = 0.05
LORA_TARGETS = ["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"]


def load_jsonl(path):
    rows = []
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            if line.strip():
                rows.append(json.loads(line))
    return rows


def tokenize_prompts(tok, rows):
    encoded = []
    for r in rows:
        msgs = [{"role": "user", "content": r["prompt"]}]
        text = tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
        assert "<think>" not in text and "</think>" not in text
        ids = tok.encode(text, add_special_tokens=False)
        encoded.append(ids)
    return encoded


@torch.no_grad()
def evaluate_model(model, eval_ids, yes_tid, no_tid, pad_tid, device):
    model.eval()
    n = len(eval_ids)
    probs_yes = [0.0] * n
    raw_masses = [0.0] * n

    for start in range(0, n, EVAL_BATCH_SIZE):
        batch = eval_ids[start : start + EVAL_BATCH_SIZE]
        B = len(batch)
        lens = [len(x) for x in batch]
        max_len = max(lens)
        input_ids = torch.full((B, max_len), pad_tid, dtype=torch.long)
        attn_mask = torch.zeros((B, max_len), dtype=torch.long)
        for b, ids in enumerate(batch):
            L = len(ids)
            input_ids[b, :L] = torch.tensor(ids, dtype=torch.long)
            attn_mask[b, :L] = 1
        input_ids = input_ids.to(device, non_blocking=True)
        attn_mask = attn_mask.to(device, non_blocking=True)

        out = model(input_ids=input_ids, attention_mask=attn_mask, use_cache=False)
        last_pos = torch.tensor([L - 1 for L in lens], dtype=torch.long, device=device)
        batch_idx = torch.arange(B, device=device)
        logits_last = out.logits[batch_idx, last_pos, :].float()  # (B, V) float32
        log_probs = F.log_softmax(logits_last, dim=-1)
        lp_yes = log_probs[:, yes_tid]
        lp_no = log_probs[:, no_tid]
        p_yes_raw = torch.exp(lp_yes)
        p_no_raw = torch.exp(lp_no)
        mass = p_yes_raw + p_no_raw
        # Numerically stable normalized P(YES | YES or NO)
        p_norm = torch.sigmoid(lp_yes - lp_no)
        for b in range(B):
            probs_yes[start + b] = round(float(p_norm[b].item()), 6)
            raw_masses[start + b] = round(float(mass[b].item()), 6)
    return probs_yes, raw_masses


def train_one_arm_seed(base_model, train_ids, train_labels, yes_tid, no_tid, pad_tid, seed, device):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)

    lora_cfg = LoraConfig(
        r=LORA_R,
        lora_alpha=LORA_ALPHA,
        lora_dropout=LORA_DROPOUT,
        target_modules=LORA_TARGETS,
        bias="none",
        task_type="CAUSAL_LM",
    )
    model = get_peft_model(base_model, lora_cfg)
    model.train()

    n = len(train_ids)
    order = list(range(n))
    random.Random(seed).shuffle(order)
    total_steps = n // BATCH_SIZE

    opt = torch.optim.AdamW(
        [p for p in model.parameters() if p.requires_grad],
        lr=LR,
        weight_decay=WEIGHT_DECAY,
    )

    def lr_lambda(step):
        if step < WARMUP_STEPS:
            return float(step + 1) / float(max(1, WARMUP_STEPS))
        prog = float(step - WARMUP_STEPS) / float(max(1, total_steps - WARMUP_STEPS))
        return 0.5 * (1.0 + math.cos(math.pi * prog))

    sched = torch.optim.lr_scheduler.LambdaLR(opt, lr_lambda)

    losses = []
    t0 = time.perf_counter()
    for step in range(total_steps):
        idxs = order[step * BATCH_SIZE : (step + 1) * BATCH_SIZE]
        batch_ids = [train_ids[i] for i in idxs]
        target_tids = [yes_tid if train_labels[i] == 1 else no_tid for i in idxs]
        lens = [len(x) for x in batch_ids]
        max_len = max(lens)

        input_ids = torch.full((BATCH_SIZE, max_len), pad_tid, dtype=torch.long)
        attn_mask = torch.zeros((BATCH_SIZE, max_len), dtype=torch.long)
        for b, ids in enumerate(batch_ids):
            L = len(ids)
            input_ids[b, :L] = torch.tensor(ids, dtype=torch.long)
            attn_mask[b, :L] = 1

        input_ids = input_ids.to(device, non_blocking=True)
        attn_mask = attn_mask.to(device, non_blocking=True)
        targets = torch.tensor(target_tids, dtype=torch.long, device=device)
        last_pos = torch.tensor([L - 1 for L in lens], dtype=torch.long, device=device)
        batch_idx = torch.arange(BATCH_SIZE, device=device)

        opt.zero_grad(set_to_none=True)
        out = model(input_ids=input_ids, attention_mask=attn_mask, use_cache=False)
        logits_last = out.logits[batch_idx, last_pos, :].float()
        loss = F.cross_entropy(logits_last, targets)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        sched.step()
        losses.append(float(loss.item()))

    train_sec = round(time.perf_counter() - t0, 2)
    return model, {
        "steps": total_steps,
        "train_sec": train_sec,
        "loss_first30_mean": round(float(np.mean(losses[:30])), 4),
        "loss_last30_mean": round(float(np.mean(losses[-30:])), 4),
    }


def main():
    t_all = time.perf_counter()
    if not MODEL_DIR:
        raise SystemExit("Set Q24_MODEL_DIR to a local Klingspor/Qwen3-1.7B-SFT checkpoint")
    os.makedirs(OUT_DIR, exist_ok=False)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False

    device = torch.device("cuda:0")
    gpu_name = torch.cuda.get_device_name(0)
    print(f"[START Q24] gpu={gpu_name} torch={torch.__version__}", flush=True)

    tok = AutoTokenizer.from_pretrained(MODEL_DIR, local_files_only=True, trust_remote_code=False)
    yes_ids = tok.encode("YES", add_special_tokens=False)
    no_ids = tok.encode("NO", add_special_tokens=False)
    assert len(yes_ids) == 1 and len(no_ids) == 1, f"YES/NO not single token: {yes_ids}, {no_ids}"
    yes_tid, no_tid = yes_ids[0], no_ids[0]
    pad_tid = tok.pad_token_id
    print(f"[TOKENS] YES={yes_tid}, NO={no_tid}, PAD={pad_tid}", flush=True)

    # Load & pre-tokenize eval_blind_unseen.jsonl and all 3 training sets once
    eval_rows = load_jsonl(os.path.join(DATA_DIR, "eval_blind_unseen.jsonl"))
    eval_ids = tokenize_prompts(tok, eval_rows)
    print(f"[EVAL DATA] n={len(eval_rows)}, max_tok={max(len(x) for x in eval_ids)}", flush=True)

    train_cache = {}
    for arm_name, fn in ARMS:
        rows = load_jsonl(os.path.join(DATA_DIR, fn))
        t_ids = tokenize_prompts(tok, rows)
        t_lbl = [int(r["label"]) for r in rows]
        train_cache[arm_name] = (t_ids, t_lbl)
        print(f"[TRAIN DATA] {arm_name}: n={len(rows)}, mean_tok={np.mean([len(x) for x in t_ids]):.1f}", flush=True)

    run_meta = {
        "started_utc": datetime.datetime.now(datetime.timezone.utc).isoformat(),
        "gpu_name": gpu_name,
        "model_dir": MODEL_DIR,
        "yes_tid": yes_tid,
        "no_tid": no_tid,
        "seeds": SEEDS,
        "runs": {},
    }

    # 1. Evaluate untouched Base model
    base_model = AutoModelForCausalLM.from_pretrained(
        MODEL_DIR,
        dtype=torch.bfloat16,
        attn_implementation="sdpa",
        local_files_only=True,
        trust_remote_code=False,
        use_safetensors=True,
    ).to(device)
    base_model.eval()
    base_norm0 = float(next(base_model.parameters()).float().norm().item())

    t_e = time.perf_counter()
    p_yes, r_mass = evaluate_model(base_model, eval_ids, yes_tid, no_tid, pad_tid, device)
    eval_sec = round(time.perf_counter() - t_e, 2)
    with open(os.path.join(OUT_DIR, "preds_Base_s0.json"), "w", encoding="utf-8") as f:
        json.dump({"arm": "Base", "seed": 0, "p_yes": p_yes, "raw_mass": r_mass}, f)
    run_meta["runs"]["Base_s0"] = {
        "eval_sec": eval_sec,
        "mean_raw_mass": round(float(np.mean(r_mass)), 4),
    }
    print(f"[Base_s0] eval_sec={eval_sec}s, mean_raw_mass={run_meta['runs']['Base_s0']['mean_raw_mass']}", flush=True)

    # 2. Train & evaluate 3 arms x 3 seeds = 9 LoRA runs (cleanly unloading LoRA after each run)
    for seed in SEEDS:
        for arm_name, _ in ARMS:
            key = f"{arm_name}_s{seed}"
            t_ids, t_lbl = train_cache[arm_name]
            # Verify base weights are 100% untouched before attaching fresh LoRA
            cur_norm = float(next(base_model.parameters()).float().norm().item())
            assert abs(cur_norm - base_norm0) < 1e-6, f"Base weight mutated: {cur_norm} != {base_norm0}"

            peft_model, tr_info = train_one_arm_seed(base_model, t_ids, t_lbl, yes_tid, no_tid, pad_tid, seed, device)
            t_e = time.perf_counter()
            p_yes, r_mass = evaluate_model(peft_model, eval_ids, yes_tid, no_tid, pad_tid, device)
            eval_sec = round(time.perf_counter() - t_e, 2)

            with open(os.path.join(OUT_DIR, f"preds_{key}.json"), "w", encoding="utf-8") as f:
                json.dump({"arm": arm_name, "seed": seed, "train_info": tr_info, "p_yes": p_yes, "raw_mass": r_mass}, f)

            tr_info["eval_sec"] = eval_sec
            tr_info["mean_raw_mass"] = round(float(np.mean(r_mass)), 4)
            run_meta["runs"][key] = tr_info
            print(
                f"[{key}] train={tr_info['train_sec']}s eval={eval_sec}s "
                f"loss={tr_info['loss_first30_mean']:.4f}->{tr_info['loss_last30_mean']:.4f} "
                f"mass={tr_info['mean_raw_mass']:.4f}",
                flush=True,
            )

            # Unload LoRA cleanly back to untouched base_model
            base_model = peft_model.unload()
            del peft_model
            gc.collect()
            torch.cuda.empty_cache()

    run_meta["finished_utc"] = datetime.datetime.now(datetime.timezone.utc).isoformat()
    run_meta["total_elapsed_sec"] = round(time.perf_counter() - t_all, 2)
    with open(os.path.join(OUT_DIR, "run_meta_q24.json"), "w", encoding="utf-8") as f:
        json.dump(run_meta, f, indent=2)
    print(f"\n[Q24 completed] total_elapsed={run_meta['total_elapsed_sec']}s", flush=True)


if __name__ == "__main__":
    main()
