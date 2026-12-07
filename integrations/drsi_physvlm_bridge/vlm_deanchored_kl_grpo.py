"""Track B Module 2: Video-VLM De-Anchored KL-GRPO Trainer & Standard HF Checkpoint Exporter.

Prototype Hugging Face Video-VLM trainer; target checkpoints require a real-video smoke test.
with PEFT LoRA + a sampled KL penalty (via PEFT disable_adapter()) + Gradient Checkpointing
on verifiable video-physics QA trajectories, then automatically merges LoRA into a standard
Hugging Face model directory ready for `rsi-physvlm benchmark physbench|causalphys|contphy`.

Supports 3 causal training arms:
  - draft_only      : Turn-0 video-physics QA KL-GRPO
  - anchored_repair : Turn-0 + Anchored Revision (wrong Turn-0 rationale pasted into prompt)
  - deanchored_dev  : Turn-0 + De-Anchored Revision (wrong rationale stripped; structured physics CoT)

Input Train JSONL schema (strictly TRAIN split only; asserted 0 overlap with --eval-exclude-ids):
  {
    "sample_id": "train_0001",
    "video_id": "scene_0001",
    "video_path": "/path/to/video.mp4",       # or null for text-only smoke tests
    "question": "If the brown block is removed, will the red ball hit the blue wall? A. Yes B. No",
    "gold_answer": "B",
    "benchmark": "causalphys",                 # causalphys | contphy | physbench
    "answer_type": "single_choice"             # single_choice | multiple_choice | open_ended
  }
"""
from __future__ import annotations

import argparse
import gc
import hashlib
import json
import math
import os
import random
import re
import time
from pathlib import Path
from typing import Any

import numpy as np

from .prompts import build_condition_suffix
from .runtime import (UPSTREAM_REV, add_upstream, atomic_json, claim_manifest, digest,
    file_lock, file_metadata, model_identity, normalize_gold, package_identity, parse_answer, sha256_file, versions)

_ANSWER_TAG_RE = re.compile(r"<answer>(.*?)</answer>", re.IGNORECASE | re.DOTALL)
_RATIONALE_TAG_RE = re.compile(r"<rationale>(.*?)</rationale>", re.IGNORECASE | re.DOTALL)
_CHOICE_LETTER_RE = re.compile(r"\b([A-E])\b")


def _sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _sha256_obj(obj: Any) -> str:
    return hashlib.sha256(json.dumps(obj, sort_keys=True, ensure_ascii=False).encode("utf-8")).hexdigest()


def parse_physics_answer(raw_text: str, answer_type: str = 'single_choice', *, benchmark: str = 'causalphys') -> tuple[str | None, str | None]:
    return parse_answer(raw_text, benchmark, answer_type)


def compute_physics_reward(
    raw_text: str,
    gold_answer: str,
    answer_type: str,
    prev_answer: str | None = None,
    prev_rationale: str | None = None,
    *, benchmark: str = 'causalphys',
) -> tuple[float, dict[str, Any]]:
    """Verifiable reward: +1.0 exact match, -0.5 unparseable or verbatim copy/repeat-wrong, 0.0 wrong."""
    ans, rat = parse_physics_answer(raw_text, answer_type=answer_type, benchmark=benchmark)
    norm_gold = normalize_gold(gold_answer, benchmark, answer_type)

    if ans is None:
        return -0.5, {"parsed": False, "correct": False, "copied": False, "answer": None, "rationale": rat, "status": "UNPARSEABLE"}

    copied = False
    if prev_answer is not None and ans == prev_answer:
        copied = True
    if prev_rationale and rat and rat.strip() == prev_rationale.strip():
        copied = True

    if ans == norm_gold:
        return 1.0, {"parsed": True, "correct": True, "copied": False, "answer": ans, "rationale": rat, "status": "CORRECT"}
    if copied:
        return -0.5, {"parsed": True, "correct": False, "copied": True, "answer": ans, "rationale": rat, "status": "REPEAT_WRONG"}
    return 0.0, {"parsed": True, "correct": False, "copied": False, "answer": ans, "rationale": rat, "status": "WRONG"}


def _seq_completion_logprobs(model, inputs: dict[str, torch.Tensor], prompt_len: int) -> torch.Tensor:
    """Exact per-token log-probabilities over completion tokens (supports both VLM multimodal & text inputs)."""
    outputs = model(**inputs, use_cache=False)
    logits = outputs.logits
    input_ids = inputs["input_ids"]
    shift_logits = logits[:, prompt_len - 1 : -1, :]
    shift_labels = input_ids[:, prompt_len:]
    log_probs = F.log_softmax(shift_logits.float(), dim=-1)
    return log_probs.gather(-1, shift_labels.unsqueeze(-1)).squeeze(-1).squeeze(0)


def _training_content(row: dict, prompt: str, n_frames: int) -> list[dict]:
    from types import SimpleNamespace
    from evaluation.physbench.visual_loader import load_image, load_video
    from physevolve.inference.hf_backend import presampled_video_metadata
    paths = [Path(p).resolve() for p in row.get('media_files', [])]
    if not paths and row.get('video_path'):
        paths = [Path(row['video_path']).resolve()]
    if not paths:
        raise ValueError('Formal VLM rows need video_path or ordered media_files')
    if row['benchmark'] == 'physbench':
        from evaluation.physbench.prompter import build_content
        item = SimpleNamespace(question=prompt, file_names=tuple(p.name for p in paths), idx=row['sample_id'])
        return build_content(item, paths, n_video_frames=n_frames, end_prompt='')
    content = []
    for path in paths:
        if path.suffix.lower() == '.mp4':
            frames = load_video(path, n_frames=n_frames)
            content.append({'type': 'video', 'video': (frames, presampled_video_metadata(frames, fps=2.0))})
        elif path.suffix.lower() in {'.png', '.jpg', '.jpeg'}:
            content.append({'type': 'image', 'image': load_image(path)})
        else:
            raise ValueError(f'Unsupported visual asset: {path}')
    content.append({'type': 'text', 'text': prompt})
    return content


def _prepare_vlm_inputs(processor: Any, content: list[dict], device: str) -> dict:
    from physevolve.inference.hf_backend import split_presampled_video
    videos, metadata, images, chat_content = [], [], [], []
    for entry in content:
        kind = entry['type']
        if kind == 'video':
            frames, info = split_presampled_video(entry['video'])
            videos.append(frames); metadata.append(info); chat_content.append({'type': 'video'})
        elif kind == 'image':
            images.append(entry['image']); chat_content.append({'type': 'image'})
        elif kind == 'text':
            chat_content.append({'type': 'text', 'text': entry['text']})
        else:
            raise ValueError(f'Unsupported content type {kind}')
    chat = processor.apply_chat_template([{'role': 'user', 'content': chat_content}], tokenize=False, add_generation_prompt=True)
    kwargs = {'text': [chat], 'return_tensors': 'pt', 'padding': True}
    if videos:
        kwargs.update(videos=videos, video_metadata=metadata, do_sample_frames=False)
    if images:
        kwargs['images'] = images
    batch = processor(**kwargs)
    return {k: v.to(device) if isinstance(v, torch.Tensor) else v for k, v in batch.items()}


def _append_completion_to_inputs(
    prompt_inputs: dict[str, torch.Tensor],
    comp_ids: list[int],
    device: str,
) -> dict[str, torch.Tensor]:
    """Concatenate sampled completion token IDs onto multimodal prompt_inputs without re-encoding video."""
    comp_t = torch.tensor([comp_ids], dtype=torch.long, device=device)
    merged: dict[str, torch.Tensor] = {}
    for k, v in prompt_inputs.items():
        if k == "input_ids":
            merged[k] = torch.cat([v, comp_t], dim=1)
        elif k == "attention_mask":
            merged[k] = torch.cat([v, torch.ones_like(comp_t)], dim=1)
        elif k in {'mm_token_type_ids', 'token_type_ids'}:
            merged[k] = torch.cat([v, torch.zeros_like(comp_t)], dim=1)
        elif k not in {'position_ids', 'cache_position'}:
            merged[k] = v
    return merged


def _build_turn0_prompt(row: dict[str, Any]) -> str:
    atype = row.get("answer_type", "single_choice")
    if atype == "multiple_choice":
        fmt = 'all correct choice letters separated by spaces (e.g. "A B")'
    elif atype == "open_ended":
        fmt = '"yes", "no", "can not answer", or a number'
    else:
        fmt = "one letter from A, B, C, or D"
    return (
        f"{row['question']}\n\n"
        "First write a concise step-by-step physical rationale (at most 6 sentences) grounded strictly in the visual evidence.\n"
        f"Then put ONLY {fmt} inside <answer>...</answer>.\n"
        "Format:\n<rationale>...</rationale>\n<answer>...</answer>"
    )


def _assert_zero_eval_overlap(train_rows: list[dict[str, Any]], exclude_path: Path | None) -> int:
    if exclude_path is None:
        raise ValueError('Formal and smoke training require an evaluation ID manifest')
    raw = exclude_path.read_text(encoding='utf-8').strip()
    records = json.loads(raw) if raw.startswith('[') else [json.loads(line) for line in raw.splitlines() if line.strip()]
    if not records or not all(isinstance(r, dict) for r in records):
        raise ValueError('Exclusions must be nonempty JSON records with benchmark, sample_id and video_id/scene_id')
    excluded, benchmarks = set(), set()
    for row in records:
        bench = row.get('benchmark')
        sid = row.get('sample_id')
        vid = row.get('video_id') or row.get('scene_id')
        if bench not in {'causalphys', 'contphy', 'physbench'} or not sid or not vid:
            raise ValueError('Every exclusion row needs benchmark, sample_id and video_id/scene_id')
        benchmarks.add(bench)
        excluded.update({(bench, 'sample', str(sid)), (bench, 'video', str(vid))})
    for row in train_rows:
        bench, sid = row.get('benchmark'), row.get('sample_id')
        vid = row.get('video_id') or row.get('scene_id')
        if bench not in benchmarks or not sid or not vid:
            raise ValueError('Every train row needs covered benchmark, sample_id and video_id/scene_id')
        if {(bench, 'sample', str(sid)), (bench, 'video', str(vid))} & excluded:
            raise ValueError(f'Train/eval overlap: {bench}/{sid}')
    return len(records)


def _preflight_training(args: argparse.Namespace) -> tuple[list[dict], dict]:
    add_upstream(args.physevolve_checkout, args.expected_upstream_rev)
    rows = [json.loads(line) for line in args.train_jsonl.read_text(encoding='utf-8').splitlines() if line.strip()]
    if not rows:
        raise ValueError('Empty training data')
    checked = _assert_zero_eval_overlap(rows, args.eval_exclude_ids)
    seen, decoded, identities = set(), set(), []
    for row in rows:
        if row.get('media_files'):
            row['media_files'] = [str((args.train_jsonl.parent / p).resolve()) for p in row['media_files']]
        if row.get('video_path'):
            row['video_path'] = str((args.train_jsonl.parent / row['video_path']).resolve())
        key = (row['benchmark'], str(row['sample_id']))
        if key in seen:
            raise ValueError(f'Duplicate train ID: {key}')
        seen.add(key)
        if not isinstance(row.get('question'), str) or not row['question'].strip():
            raise ValueError('Missing training question')
        normalize_gold(row['gold_answer'], row['benchmark'], row.get('answer_type', 'single_choice'))
        paths = row.get('media_files', []) or ([row['video_path']] if row.get('video_path') else [])
        if not paths and not args.text_only_smoke:
            raise ValueError('A formal VLM training row has no media')
        identities.append({'benchmark': key[0], 'sample_id': key[1], 'media': [file_metadata(Path(p)) for p in paths]})
        if not args.text_only_smoke and row['benchmark'] not in decoded:
            _training_content(row, _build_turn0_prompt(row), args.n_video_frames)
            decoded.add(row['benchmark'])
    cli = {k: str(v.resolve()) if isinstance(v, Path) else v for k, v in vars(args).items() if k != 'preflight_only'}
    config = {'cli_args': cli, 'train_rows': len(rows), 'train_jsonl_sha256': sha256_file(args.train_jsonl),
              'eval_exclusions_sha256': sha256_file(args.eval_exclude_ids), 'eval_excluded_rows_checked': checked,
              'eval_overlap_status': 'CHECKED', 'eval_overlap_count': 0, 'train_media': identities,
              'model': model_identity(args.model_path, args.out_dir.parent / '.model-identity'),
              'package': package_identity(), 'versions': versions()}
    return rows, config


def train_vlm_kl_grpo(args: argparse.Namespace) -> dict[str, Any]:
    global torch, F
    train_rows, run_config = _preflight_training(args)
    out_dir = args.out_dir
    out_dir.mkdir(parents=True, exist_ok=True)
    log_path = out_dir / 'grpo_steps.jsonl'
    allowed = {'training_manifest.json', 'training_manifest.json.lock', 'preflight.json', 'training.lock', 'train.log'}
    if any(p.name not in allowed for p in out_dir.iterdir()):
        raise ValueError('Training output is not fresh. Logs/checkpoints are preserved; choose a new OUT_ROOT. Training resume is not implemented.')
    claim_manifest(out_dir / 'training_manifest.json', run_config, journal=log_path)
    if args.preflight_only:
        atomic_json(out_dir / 'preflight.json', {'status': 'CPU_TRAINING_PREFLIGHT_PASS_GPU_NOT_VALIDATED',
                    'rows': len(train_rows), 'eval_overlap_status': 'CHECKED', 'versions': run_config['versions']})
        return {'status': 'CPU_TRAINING_PREFLIGHT_PASS_GPU_NOT_VALIDATED', 'rows': len(train_rows)}
    import torch
    import torch.nn.functional as F
    from peft import LoraConfig, get_peft_model
    from transformers import AutoModelForCausalLM, AutoModelForImageTextToText, AutoProcessor, AutoTokenizer
    if not torch.cuda.is_available() and not args.text_only_smoke:
        raise RuntimeError('Formal video training requires a CUDA device; refusing silent CPU training')
    atomic_json(out_dir / 'training_started.json', {'time_unix': time.time(), 'fingerprint': digest(run_config)})
    t0 = time.monotonic()
    torch.manual_seed(args.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(args.seed)
    random.seed(args.seed)

    device = "cuda:0" if torch.cuda.is_available() else "cpu"
    dtype = torch.bfloat16 if device.startswith("cuda") else torch.float32

    if args.text_only_smoke:
        processor = AutoTokenizer.from_pretrained(args.model_path, local_files_only=True)
        if processor.pad_token_id is None:
            processor.pad_token_id = processor.eos_token_id
        base = AutoModelForCausalLM.from_pretrained(
            args.model_path, local_files_only=True, dtype=dtype,
            device_map={"": device}, attn_implementation="sdpa",
        )
        eos_id = processor.eos_token_id
        pad_id = processor.pad_token_id
    else:
        processor = AutoProcessor.from_pretrained(args.model_path, local_files_only=True, trust_remote_code=True)
        base = AutoModelForImageTextToText.from_pretrained(
            args.model_path, local_files_only=True, dtype=dtype,
            device_map={"": device}, trust_remote_code=True,
        )
        tok = processor.tokenizer
        eos_id = tok.eos_token_id
        pad_id = tok.pad_token_id if tok.pad_token_id is not None else eos_id

    if args.gradient_checkpointing:
        base.gradient_checkpointing_enable()
        base.enable_input_require_grads()

    lora_cfg = LoraConfig(
        r=args.lora_rank,
        lora_alpha=2 * args.lora_rank,
        lora_dropout=0.0,
        bias="none",
        task_type="CAUSAL_LM",
        target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
    )
    model = get_peft_model(base, lora_cfg)
    opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=args.lr, weight_decay=0.01)

    def _encode(prompt_txt: str, row: dict) -> dict[str, torch.Tensor]:
        if args.text_only_smoke:
            chat = processor.apply_chat_template(
                [{"role": "user", "content": prompt_txt}], tokenize=False, add_generation_prompt=True
            )
            return {k: v.to(device) for k, v in processor(chat, return_tensors="pt", add_special_tokens=False).items()}
        return _prepare_vlm_inputs(processor, _training_content(row, prompt_txt, args.n_video_frames), device=device)

    def _decode(ids: list[int]) -> str:
        if args.text_only_smoke:
            return processor.decode(ids, skip_special_tokens=True)
        return processor.tokenizer.decode(ids, skip_special_tokens=True)

    def _sample_group(prompt_inputs: dict[str, torch.Tensor], group_size: int) -> tuple[list[list[int]], list[str]]:
        p_len = int(prompt_inputs["input_ids"].shape[1])
        comp_ids_list, texts = [], []
        model.eval()
        with torch.inference_mode():
            for _ in range(group_size):
                out = model.generate(
                    **prompt_inputs,
                    do_sample=True,
                    temperature=args.temperature,
                    top_p=0.95,
                    repetition_penalty=1.0,
                    max_new_tokens=args.max_new_tokens,
                    use_cache=True,
                    pad_token_id=pad_id,
                )
                seq = out[0, p_len:].tolist()
                if eos_id in seq:
                    seq = seq[: seq.index(eos_id) + 1]
                comp_ids_list.append(seq)
                texts.append(_decode(seq))
        return comp_ids_list, texts

    def _grpo_update_step(
        step_idx: int,
        ep: int,
        kind: str,
        row: dict[str, Any],
        prompt_inputs: dict[str, torch.Tensor],
        prev_ans: str | None,
        prev_rat: str | None,
    ) -> tuple[bool, float, list[dict[str, Any]]]:
        comp_ids_list, texts = _sample_group(prompt_inputs, args.group_size)
        rewards, infos = [], []
        for txt in texts:
            r, inf = compute_physics_reward(
                txt, row["gold_answer"], row.get("answer_type", "single_choice"),
                prev_answer=prev_ans, prev_rationale=prev_rat, benchmark=row["benchmark"],
            )
            rewards.append(r)
            infos.append(inf)

        mean_r = sum(rewards) / args.group_size
        std_r = math.sqrt(sum((r - mean_r) ** 2 for r in rewards) / args.group_size)
        cand_log = [
            {"idx": i, "reward": rewards[i], **infos[i], "out_tokens": len(comp_ids_list[i]), "raw": texts[i], "completion_token_ids": comp_ids_list[i]}
            for i in range(args.group_size)
        ]

        if std_r < 1e-5:
            with log_path.open("a", encoding="utf-8") as f:
                f.write(json.dumps({
                    "step": step_idx, "ep": ep, "kind": kind, "sample_id": row["sample_id"],
                    "mean_r": round(mean_r, 4), "std_r": round(std_r, 4), "updated": False, "candidates": cand_log, "prompt_sha256": digest(prompt_inputs["input_ids"].tolist()), "benchmark": row["benchmark"],
                }) + "\n")
            return False, 0.0, cand_log

        advs = [(r - mean_r) / (std_r + 1e-6) for r in rewards]
        model.train()
        opt.zero_grad(set_to_none=True)
        p_len = int(prompt_inputs["input_ids"].shape[1])
        step_kl, valid_g = 0.0, 0
        for comp_ids, adv in zip(comp_ids_list, advs):
            if not comp_ids:
                continue
            full_inputs = _append_completion_to_inputs(prompt_inputs, comp_ids, device=device)
            model.eval()
            with torch.no_grad():
                with model.disable_adapter():
                    ref_lp = _seq_completion_logprobs(model, full_inputs, p_len)
            model.train()
            pol_lp = _seq_completion_logprobs(model, full_inputs, p_len)
            log_ratio = (ref_lp - pol_lp).clamp(-20.0, 20.0)
            kl = torch.exp(log_ratio) - log_ratio - 1.0
            loss = (-(adv * pol_lp).mean() + args.beta_kl * kl.mean()) / args.group_size
            loss.backward()
            step_kl += float(kl.mean().detach())
            valid_g += 1

        avg_kl = step_kl / max(1, valid_g)
        if valid_g > 0:
            torch.nn.utils.clip_grad_norm_([p for p in model.parameters() if p.requires_grad], 1.0)
            opt.step()

        with log_path.open("a", encoding="utf-8") as f:
            f.write(json.dumps({
                "step": step_idx, "ep": ep, "kind": kind, "sample_id": row["sample_id"],
                "mean_r": round(mean_r, 4), "std_r": round(std_r, 4), "kl": round(avg_kl, 5),
                "updated": valid_g > 0, "candidates": cand_log, "prompt_sha256": digest(prompt_inputs["input_ids"].tolist()), "benchmark": row["benchmark"],
            }) + "\n")
        return valid_g > 0, avg_kl, cand_log

    total_steps, total_updates = 0, 0
    kl_vals: list[float] = []

    for ep in range(args.epochs):
        items = list(train_rows)
        random.Random(args.seed + ep).shuffle(items)
        for row in items:
            if args.max_steps > 0 and total_steps >= args.max_steps:
                break
            # 1. Draft GRPO step
            total_steps += 1
            t0_prompt = _build_turn0_prompt(row)
            t0_inputs = _encode(t0_prompt, row)
            upd, kl, cand_log = _grpo_update_step(total_steps, ep, "draft", row, t0_inputs, None, None)
            if upd:
                total_updates += 1
                kl_vals.append(kl)

            # 2. On-policy Repair GRPO step (if arm != draft_only and there was a wrong candidate in Turn-0)
            if args.arm != "draft_only" and (args.max_steps == 0 or total_steps < args.max_steps):
                wrong_cands = [c for c in cand_log if not c["correct"] and c["parsed"]]
                if wrong_cands:
                    prev_ans = wrong_cands[0]["answer"]
                    prev_rat = wrong_cands[0].get("rationale") or f"Prior reasoning selected {prev_ans}."
                    cond = "feedback_anchored" if args.arm == "anchored_repair" else "feedback_deanchored"
                    rep_suffix = build_condition_suffix(
                        benchmark=row.get("benchmark", "causalphys"),
                        condition=cond,
                        prev_answer=prev_ans,
                        prev_rationale=prev_rat,
                        answer_type=row.get("answer_type", "single_choice"),
                    )
                    rep_inputs = _encode(row["question"] + rep_suffix, row)
                    total_steps += 1
                    upd2, kl2, _ = _grpo_update_step(total_steps, ep, args.arm, row, rep_inputs, prev_ans, prev_rat if args.arm == "anchored_repair" else None)
                    if upd2:
                        total_updates += 1
                        kl_vals.append(kl2)
        if args.max_steps > 0 and total_steps >= args.max_steps:
            break

    # Save LoRA adapter + SHA256
    adapter_dir = out_dir / "lora_adapter"
    adapter_dir.mkdir(parents=True, exist_ok=True)
    model.save_pretrained(adapter_dir)
    processor.save_pretrained(adapter_dir)
    adapter_sha = _sha256_file(adapter_dir / "adapter_model.safetensors")

    # Export merged standard HF checkpoint for direct `rsi-physvlm benchmark ... --model-path` consumption!
    merged_dir = Path(args.merged_out_dir) if args.merged_out_dir else (out_dir / "merged_hf_model")
    if args.export_merged:
        merged_dir.mkdir(parents=True, exist_ok=True)
        merged_model = model.merge_and_unload()
        merged_model.save_pretrained(merged_dir)
        processor.save_pretrained(merged_dir)
        del merged_model
    else:
        del model

    del base, opt
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    stats = {
        "arm": args.arm,
        "total_steps": total_steps,
        "total_updates": total_updates,
        "mean_kl": round(sum(kl_vals) / max(1, len(kl_vals)), 5),
        "adapter_safetensors_sha256": adapter_sha,
        "merged_hf_dir": str(merged_dir) if args.export_merged else None,
        "wall_seconds": round(time.monotonic() - t0, 2),
    }
    atomic_json(out_dir / 'train_stats.json', stats)
    atomic_json(out_dir / 'complete.json', {'fingerprint': digest(run_config), 'stats': stats})
    print(json.dumps(stats, indent=2), flush=True)
    return stats


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--physevolve-checkout', type=Path, required=True)
    p.add_argument('--expected-upstream-rev', default=UPSTREAM_REV)
    p.add_argument('--preflight-only', action='store_true')
    p.add_argument("--model-path", type=Path, required=True)
    p.add_argument("--train-jsonl", type=Path, required=True)
    p.add_argument('--eval-exclude-ids', type=Path, required=True, help='Complete held-out benchmark/sample/video ID manifest')
    p.add_argument("--arm", choices=("draft_only", "anchored_repair", "deanchored_dev"), default="deanchored_dev")
    p.add_argument("--out-dir", type=Path, required=True)
    p.add_argument("--merged-out-dir", type=Path, default=None)
    p.add_argument("--export-merged", action="store_true", help="Merge LoRA into a standalone HF checkpoint directory for PhysEvolve eval")
    p.add_argument("--epochs", type=int, default=1)
    p.add_argument("--group-size", type=int, default=4)
    p.add_argument("--lora-rank", type=int, default=16)
    p.add_argument("--lr", type=float, default=2e-5)
    p.add_argument("--beta-kl", type=float, default=0.04)
    p.add_argument("--temperature", type=float, default=0.8)
    p.add_argument("--max-new-tokens", type=int, default=384)
    p.add_argument("--n-video-frames", type=int, default=8)
    p.add_argument("--gradient-checkpointing", action="store_true")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--max-steps", type=int, default=0)
    p.add_argument("--text-only-smoke", action="store_true", help="Use AutoModelForCausalLM without video inputs for fast local GPU smoke verification")
    args = p.parse_args(argv)
    if args.epochs < 1 or args.group_size < 2 or args.max_steps < 0 or args.max_new_tokens < 1 or args.n_video_frames < 1:
        p.error('Invalid epoch/group/step/token/frame limits')
    args.out_dir.mkdir(parents=True, exist_ok=True)
    with file_lock(args.out_dir / 'training.lock'):
        print(json.dumps(train_vlm_kl_grpo(args), indent=2), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
