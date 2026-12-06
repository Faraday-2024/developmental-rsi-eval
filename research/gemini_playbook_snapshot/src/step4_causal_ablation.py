"""Step 4: Budget-Matched Causal Ablation (draft_only_grpo vs repair_only_grpo vs joint dev_grpo_1.5b).

Matches Step 3 EXACTLY on:
  - Total GRPO steps: 226 (exact same 1,356 on-policy rollout budget)
  - Group size G=6, lr=4e-5, beta_kl=0.04, LoRA r=16/alpha=32, same MBPP+ 221 non-eval pool
  - Dual-benchmark evaluation with ZERO external scaffold on MBPP+ eval (n=120) + HumanEval+ OOD (n=60)
  - Computes paired bootstrap 95% CI and exact McNemar p-values against BOTH `base_1.5b_diag` and `dev_grpo_1.5b`.
"""
import argparse
import json
import random
import time
from pathlib import Path

from .dataset import prepare_tasks
from .experiment import _load_jsonl_index
from .mbpp import prepare_mbpp_splits
from .step1_cross_dataset import summarize_arms
from .step3_kl_grpo import (
    build_grpo_prompt_pool,
    enrich_copy_rate,
    eval_model_dual_benchmarks,
    train_kl_grpo,
)


def make_matched_pool(full_pool: list[dict], variant: str, target_steps: int = 226, seed: int = 42) -> list[dict]:
    if variant == "draft_only":
        sub = [x for x in full_pool if x["kind"] == "draft"]
    elif variant == "repair_only":
        sub = [x for x in full_pool if x["kind"] == "repair"]
    else:
        raise ValueError(f"Unknown variant: {variant}")
    assert len(sub) > 0, f"Empty subset for {variant}"

    out = []
    pass_idx = 0
    while len(out) < target_steps:
        chunk = list(sub)
        random.Random(seed + pass_idx).shuffle(chunk)
        out.extend(chunk)
        pass_idx += 1
    return out[:target_steps]


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--variant", choices=["draft_only", "repair_only"], required=True)
    p.add_argument("--target-steps", type=int, default=226)
    p.add_argument("--group-size", type=int, default=6)
    p.add_argument("--lr", type=float, default=4e-5)
    p.add_argument("--beta-kl", type=float, default=0.04)
    args = p.parse_args()

    t0 = time.monotonic()
    step3_dir = Path("/root/rivermind-data/drsi_playbook_exp/results/step3_kl_grpo_1.5b")
    work_dir = Path(f"/root/rivermind-data/drsi_playbook_exp/results/step4_{args.variant}_1.5b")
    work_dir.mkdir(parents=True, exist_ok=True)

    mbpp = prepare_mbpp_splits(train_size=120, eval_size=120)
    he = prepare_tasks(stage1_size=40, stage2_size=60)

    full_pool = build_grpo_prompt_pool(step3_dir, mbpp)
    matched_pool = make_matched_pool(full_pool, args.variant, target_steps=args.target_steps, seed=42)
    print(f"[ABLATION {args.variant}] Exact matched pool size = {len(matched_pool)} steps (unique prompts = {len({x['task_id'] for x in matched_pool})})", flush=True)

    # Train 1 epoch over the exact target_steps matched list
    train_stats = train_kl_grpo(
        work_dir, mbpp, matched_pool,
        epochs=1, group_size=args.group_size, lr=args.lr, beta_kl=args.beta_kl, max_steps=0,
    )
    print(f"[ABLATION {args.variant}] TRAIN STATS:", json.dumps(train_stats, indent=2), flush=True)

    arm_name = f"{args.variant}_grpo_1.5b"
    cand_m, cand_h = eval_model_dual_benchmarks(work_dir, arm_name, work_dir / "lora_dev_grpo", mbpp, he)

    # Load existing Step 3 base_1.5b_diag and joint dev_grpo_1.5b episodes for exact paired 3-way stats
    s3_m = _load_jsonl_index(step3_dir / "eval_mbpp_episodes.jsonl", lambda x: (x["arm"], x["task_id"]))
    s3_h = _load_jsonl_index(step3_dir / "eval_he_episodes.jsonl", lambda x: (x["arm"], x["task_id"]))
    mbpp_ids = mbpp["splits"]["eval"]
    he_ids = he["splits"]["stage2"]

    base_m = [s3_m[("base_1.5b_diag", t)] for t in mbpp_ids]
    joint_m = [s3_m[("dev_grpo_1.5b", t)] for t in mbpp_ids]
    base_h = [s3_h[("base_1.5b_diag", t)] for t in he_ids]
    joint_h = [s3_h[("dev_grpo_1.5b", t)] for t in he_ids]

    pairs = [
        (arm_name, "base_1.5b_diag"),
        ("dev_grpo_1.5b", arm_name),
        ("dev_grpo_1.5b", "base_1.5b_diag"),
    ]

    m_arms = {"base_1.5b_diag": base_m, arm_name: cand_m, "dev_grpo_1.5b": joint_m}
    h_arms = {"base_1.5b_diag": base_h, arm_name: cand_h, "dev_grpo_1.5b": joint_h}
    c_arms = {"base_1.5b_diag": base_m + base_h, arm_name: cand_m + cand_h, "dev_grpo_1.5b": joint_m + joint_h}

    m_stats = summarize_arms(m_arms, pairs)
    h_stats = summarize_arms(h_arms, pairs)
    c_stats = summarize_arms(c_arms, pairs)
    enrich_copy_rate(m_stats["arm_summary"], m_arms)
    enrich_copy_rate(h_stats["arm_summary"], h_arms)
    enrich_copy_rate(c_stats["arm_summary"], c_arms)

    summary = {
        "variant": args.variant,
        "matched_steps": args.target_steps,
        "wall_seconds": round(time.monotonic() - t0, 2),
        "train_stats": train_stats,
        "mbpp_eval_120": m_stats,
        "humaneval_ood_60": h_stats,
        "combined_180": c_stats,
    }
    (work_dir / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2), flush=True)


if __name__ == "__main__":
    main()
