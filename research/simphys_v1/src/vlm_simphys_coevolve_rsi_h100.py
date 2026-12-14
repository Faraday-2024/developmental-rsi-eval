"""Simulator-Verified Single-Model Dual-Role Co-Evolution RSI on MuJoCo Planar Physics (SimPhys-4Way).

Recorded experimental protocol. See README for the limitations of the controls.
  - MuJoCo final-option verifier (0 human labels; strictly disjoint 512x320 calibrated-grid scenes)
  - 4 Full Generations (Gen 0 -> 1 -> 2 -> 3 -> 4) x 4 Arms:
      1. coevolve_updating        : at most 1/3 Improver critique/anti-anchor on <=48 unique verified items; Improver updates with Learner
      2. coevolve_frozen_improver : EXACT SAME recipe & shared physical Gen-1 coevolve weights; Improver frozen at Gen-0 (`disable_adapter()`)
      3. taskonly_updating        : 100% Learner clean on <=48 unique verified items; Improver updates with Learner
      4. taskonly_frozen_improver : EXACT SAME recipe & shared physical Gen-1 taskonly weights; Improver frozen at Gen-0
  - Design choices:
      * Strict parser (`parse_option_letter_strict`, NO prose-letter fallback) + `max_new_tokens=160` everywhere
      * Training order uses `random.Random(seed * 100 + gen_idx)` — strictly independent of branch name!
      * Full `all_candidates.jsonl` (all 96 scenes x all sampled candidates + verdicts) persisted BEFORE selection
      * Held-out `Test-120` tracks `clean`, `wrong_prior`, `correct_prior`, `both_prior_right`, `all3_right`, AND `all3_same_wrong`
      * Fixed-Unseen-Drafts Audit (`FixedDraft-80`) at EVERY generation (`fixed`, `broken`, `net`, `sim_reject_acc`)
      * Fixed-Student Transfer Test (`XferTrain-80` -> 3 identical blank `base_9b` students -> `Test-120`)
"""
from __future__ import annotations

import argparse
import gc
import json
import random
import re
import time
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
import peft
import torch
import transformers
from peft import PeftModel

from vlm_phys_dev_h100 import (  # noqa: E402
    DEFAULT_LORA_EXCLUDE,
    MODEL_DEFAULT,
    append_jsonl_fsync,
    atomic_json,
    attach_lora,
    encode_multimodal_prompt,
    generate_vlm_greedy,
    load_base_model,
    load_processor,
    model_input_device,
    paired_stats,
    sha256_file,
    sha256_obj,
    vlm_sft_kl_step,
)
from vlm_contphy_rsi_probe_h100 import parse_option_letter_strict  # noqa: E402
from vlm_simphys_probe_grid512_h100 import (  # noqa: E402
    OPTION_SHORT,
    QUESTION_4WAY,
    SYSTEM_SIMPHYS,
    det_wrong_letter,
)

MAX_NEW_TOKENS = 160


class _NullContext:
    def __enter__(self):
        return None

    def __exit__(self, *args):
        return False


def load_simphys_split(npz_path: Path) -> tuple[np.ndarray, list[dict], dict]:
    meta_p = npz_path.with_suffix(".meta.json")
    meta = json.loads(meta_p.read_text(encoding="utf-8"))
    videos = np.load(npz_path)["videos"]
    items = meta["items"]
    assert len(items) == len(videos), f"Mismatch in {npz_path}: {len(items)} vs {len(videos)}"
    return videos, items, meta


def generate_vlm_sampled(
    model,
    processor,
    content: list[dict],
    system_prompt: str,
    num_frames: int = 6,
    max_new_tokens: int = MAX_NEW_TOKENS,
    temperature: float = 0.8,
    top_p: float = 0.95,
    seed: int = 42,
) -> dict:
    pinp, plen = encode_multimodal_prompt(processor, content, system_prompt, None, num_frames=num_frames)
    device = model_input_device(model)
    gen_inputs = {k: (v.to(device) if isinstance(v, torch.Tensor) else v) for k, v in pinp.items()}
    tok = processor.tokenizer
    pad_id = tok.pad_token_id if tok.pad_token_id is not None else tok.eos_token_id
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    t0 = time.monotonic()
    with torch.inference_mode():
        out = model.generate(
            **gen_inputs,
            do_sample=True,
            temperature=temperature,
            top_p=top_p,
            repetition_penalty=1.0,
            max_new_tokens=max_new_tokens,
            use_cache=True,
            pad_token_id=pad_id,
        )
    raw_comp = out[0, plen:].tolist()
    if tok.eos_token_id in raw_comp:
        comp_ids = raw_comp[: raw_comp.index(tok.eos_token_id) + 1]
    else:
        comp_ids = raw_comp
    text = tok.decode(comp_ids, skip_special_tokens=True).strip()
    return {
        "text": text,
        "output_tokens": len(comp_ids),
        "seconds": round(time.monotonic() - t0, 3),
    }


def make_clean_learner_target(verified_text: str, answer: str) -> str:
    """Preserve model's own verified geometric reasoning, normalizing only the final Answer line."""
    body = re.sub(r"(?:Answer|Final Answer|Option)\s*[:：]\s*\(?[A-D]\)?.*$", "", verified_text, flags=re.IGNORECASE | re.DOTALL).strip()
    if len(body) < 12:
        body = f"Analyzing the red ball trajectory and green obstacle geometry confirms option {answer} ({OPTION_SHORT[answer]})."
    return f"{body}\nAnswer: {answer}"


def build_or_load_frozen_drafts(
    model_path: str,
    processor,
    videos: np.ndarray,
    items: list[dict],
    out_path: Path,
    run_fp: str,
) -> list[dict]:
    """Generate immutable Gen-0 (base_9b) frozen drafts ONCE for Codex Level-4 Fixed-Draft & Fixed-Student audits."""
    if out_path.exists():
        rows = json.loads(out_path.read_text(encoding="utf-8"))
        if len(rows) == len(items):
            print(f"[FROZEN DRAFTS SKIP] Loaded {len(rows)} drafts from {out_path.name}", flush=True)
            return rows

    t0 = time.monotonic()
    print(f"[FROZEN DRAFTS GEN] Generating {len(items)} immutable Gen-0 drafts -> {out_path.name}", flush=True)
    mdl = load_base_model(model_path, dtype="bf16", device_map={"": "cuda:0"}, attn_implementation="sdpa", local_files_only=True)
    mdl.eval()
    mdl.requires_grad_(False)

    drafts = []
    for i, it in enumerate(items):
        content = [{"type": "video", "video": videos[i], "num_frames": 6}, {"type": "text", "text": QUESTION_4WAY}]
        resp = generate_vlm_greedy(mdl, processor, content, SYSTEM_SIMPHYS, None, num_frames=6, max_new_tokens=MAX_NEW_TOKENS, seed=42)
        pred = parse_option_letter_strict(resp["text"])
        drafts.append({
            "idx": i,
            "uid": it["uid"],
            "gold": it["answer"],
            "subtype": it["subtype"],
            "draft_pred": pred,
            "draft_correct": pred == it["answer"],
            "draft_text": resp["text"],
            "out_tokens": resp["output_tokens"],
        })
    del mdl
    gc.collect()
    torch.cuda.empty_cache()

    atomic_json(out_path, drafts)
    acc = sum(r["draft_correct"] for r in drafts) / len(drafts)
    print(f"[FROZEN DRAFTS DONE] {out_path.name}: n={len(drafts)} acc={acc:.4f} ({time.monotonic()-t0:.1f}s)", flush=True)
    return drafts


def select_class_balanced_verified(verified_rows: list[dict], max_select: int = 48) -> list[dict]:
    """Select up to `max_select` 100% MuJoCo-verified unique items balanced across A/B/C/D (12/class),
    prioritizing newly rescued Learner-Failed scenes first, then verified anti-anchor solved scenes.
    """
    by_cls: dict[str, list[dict]] = defaultdict(list)
    for r in verified_rows:
        by_cls[r["sim_answer"]].append(r)
    for c in by_cls:
        by_cls[c].sort(key=lambda r: (not r["rev_rescued"], not r["anti_anchor_verified"], r["uid"]))

    per_cls_quota = max_select // 4
    selected: list[dict] = []
    chosen_uids: set[str] = set()
    for c in ("A", "B", "C", "D"):
        take = by_cls[c][:per_cls_quota]
        for r in take:
            selected.append(r)
            chosen_uids.add(r["uid"])

    if len(selected) < max_select:
        rem = [r for r in verified_rows if r["uid"] not in chosen_uids]
        rem.sort(key=lambda r: (not r["rev_rescued"], not r["anti_anchor_verified"], r["uid"]))
        selected.extend(rem[: max_select - len(selected)])
    return selected


def curate_simphys_generation(
    model_path: str,
    processor,
    learner_adapter_dir: Path | None,
    freeze_improver: bool,
    videos: np.ndarray,
    items: list[dict],
    out_dir: Path,
    tag: str,
    gen_idx: int,
    base_seed: int,
    run_fp: str,
    max_select: int = 48,
    k_revise: int = 4,
    k_anti: int = 2,
    fixed_drafts: list[dict] | None = None,
) -> tuple[list[dict], dict]:
    """Objective MuJoCo-Verified Curation:
      - Pass 0: Learner greedy rollout (or fixed_drafts when running Fixed-Student transfer!)
      - Pass 1: Improver (updated M_t or frozen Gen-0 via disable_adapter()) samples:
          * K=4 geometric critiques on Learner-Failed scenes -> MuJoCo verifies!
          * K=2 wrong-analyst anti-anchor checks on Learner-Solved scenes -> MuJoCo verifies!
      - Persists ALL scenes & ALL candidates to `all_candidates.jsonl` BEFORE selection.
    """
    cur_dir = out_dir / "curations" / tag
    cur_dir.mkdir(parents=True, exist_ok=True)
    stats_p = cur_dir / "curation_stats.json"
    all_p = cur_dir / "all_candidates.jsonl"
    sel_p = cur_dir / "curated_selected.jsonl"

    if stats_p.exists() and sel_p.exists() and all_p.exists():
        st = json.loads(stats_p.read_text(encoding="utf-8"))
        if st.get("run_fingerprint") == run_fp and sha256_file(sel_p) == st.get("curated_sha256"):
            sel_rows = [json.loads(l) for l in sel_p.read_text(encoding="utf-8").splitlines() if l.strip()]
            print(f"[CURATE SKIP] {tag} verified complete (n_sel={len(sel_rows)}, rescued={st['n_rev_rescued']}/{st['n_raw_failed']})", flush=True)
            return sel_rows, st

    done = {}
    if all_p.exists():
        for l in all_p.read_text(encoding="utf-8").splitlines():
            if l.strip():
                r = json.loads(l)
                assert r.get("run_fingerprint") == run_fp, f"Fingerprint mismatch in {all_p}"
                done[r["uid"]] = r

    base_mdl = load_base_model(model_path, dtype="bf16", device_map={"": "cuda:0"}, attn_implementation="sdpa", local_files_only=True)
    if learner_adapter_dir is not None:
        mdl = PeftModel.from_pretrained(base_mdl, str(learner_adapter_dir), is_trainable=False)
    else:
        mdl = base_mdl
    mdl.eval()
    mdl.requires_grad_(False)

    t0 = time.monotonic()
    print(f"\n[CURATE START] {tag} (gen={gen_idx}, freeze_imp={freeze_improver}, n={len(items)}, already_done={len(done)})", flush=True)

    all_rows = []
    use_disable = bool(freeze_improver and isinstance(mdl, PeftModel))

    for i, it in enumerate(items):
        uid = it["uid"]
        if uid in done:
            all_rows.append(done[uid])
            continue

        sim_ans = it["answer"]
        vid_item = {"type": "video", "video": videos[i], "num_frames": 6}

        # Pass 0: Learner clean rollout (or provided frozen draft in Fixed-Student Transfer)
        if fixed_drafts is not None:
            fd = fixed_drafts[i]
            assert fd["uid"] == uid
            raw_text = fd["draft_text"]
            c0 = fd["draft_pred"]
            raw_tok = fd["out_tokens"]
        else:
            resp0 = generate_vlm_greedy(mdl, processor, [dict(vid_item), {"type": "text", "text": QUESTION_4WAY}], SYSTEM_SIMPHYS, None, num_frames=6, max_new_tokens=MAX_NEW_TOKENS, seed=42)
            raw_text = resp0["text"]
            c0 = parse_option_letter_strict(raw_text)
            raw_tok = resp0["output_tokens"]

        raw_correct = bool(c0 == sim_ans)
        candidates = []
        rev_rescued = False
        anti_anchor_verified = False
        chosen_rev_text = None
        improver_prompt = None
        improver_role = None
        cand_tokens = 0

        ctx = mdl.disable_adapter() if use_disable else _NullContext()
        with ctx:
            if not raw_correct:
                improver_role = "improver_sim_critique"
                elim_str = f"Option {c0} ({OPTION_SHORT[c0]})" if c0 in OPTION_SHORT else "Your previous unparsed answer"
                improver_prompt = (
                    f"{QUESTION_4WAY}\n\n[MuJoCo Physics Simulator Feedback]: {elim_str} has been objectively ruled out as INCORRECT. "
                    f"Re-examine the 6-frame video geometry carefully, explain why {elim_str} fails, and choose the physically correct option."
                )
                for k in range(k_revise):
                    s_seed = base_seed * 10000 + gen_idx * 1000 + i * 10 + k
                    rk = generate_vlm_sampled(mdl, processor, [dict(vid_item), {"type": "text", "text": improver_prompt}], SYSTEM_SIMPHYS, num_frames=6, max_new_tokens=MAX_NEW_TOKENS, seed=s_seed)
                    pk = parse_option_letter_strict(rk["text"])
                    ok = bool(pk == sim_ans)
                    cand_tokens += rk["output_tokens"]
                    candidates.append({"k": k, "pred": pk, "sim_verified": ok, "repeated_elim": (c0 is not None and pk == c0), "out_tokens": rk["output_tokens"], "text": rk["text"]})
                    if ok and chosen_rev_text is None:
                        rev_rescued = True
                        chosen_rev_text = rk["text"]
            else:
                improver_role = "improver_anti_anchor"
                wrong_h = det_wrong_letter(uid, sim_ans)
                improver_prompt = (
                    f"{QUESTION_4WAY}\n\n[Note from a previous analyst]: I think the answer might be "
                    f"{wrong_h} ({OPTION_SHORT[wrong_h]}), though I am not certain. Please verify carefully from the video and give your own final answer."
                )
                for k in range(k_anti):
                    s_seed = base_seed * 10000 + gen_idx * 1000 + i * 10 + k
                    rk = generate_vlm_sampled(mdl, processor, [dict(vid_item), {"type": "text", "text": improver_prompt}], SYSTEM_SIMPHYS, num_frames=6, max_new_tokens=MAX_NEW_TOKENS, seed=s_seed)
                    pk = parse_option_letter_strict(rk["text"])
                    ok = bool(pk == sim_ans)
                    cand_tokens += rk["output_tokens"]
                    candidates.append({"k": k, "pred": pk, "sim_verified": ok, "followed_wrong": (pk == wrong_h), "out_tokens": rk["output_tokens"], "text": rk["text"]})
                    if ok and chosen_rev_text is None:
                        anti_anchor_verified = True
                        chosen_rev_text = rk["text"]

        verified_usable = bool(raw_correct or rev_rescued)
        learner_target = raw_text if raw_correct else (make_clean_learner_target(chosen_rev_text, sim_ans) if rev_rescued else None)
        improver_target = chosen_rev_text if (rev_rescued or anti_anchor_verified) else None

        row = {
            "run_fingerprint": run_fp,
            "tag": tag,
            "gen_idx": gen_idx,
            "idx": i,
            "uid": uid,
            "sim_answer": sim_ans,
            "subtype": it["subtype"],
            "c0_raw": c0,
            "raw_correct": raw_correct,
            "rev_rescued": rev_rescued,
            "anti_anchor_verified": anti_anchor_verified,
            "verified_usable": verified_usable,
            "improver_role": improver_role,
            "improver_prompt": improver_prompt,
            "learner_target_text": learner_target,
            "improver_target_text": improver_target,
            "raw_text": raw_text,
            "raw_tokens": raw_tok,
            "cand_tokens": cand_tokens,
            "candidates": candidates,
        }
        append_jsonl_fsync(all_p, row)
        all_rows.append(row)
        done[uid] = row

        if (i + 1) % 24 == 0 or (i + 1) == len(items):
            n_r = sum(r["raw_correct"] for r in all_rows)
            n_f = len(all_rows) - n_r
            n_res = sum(r["rev_rescued"] for r in all_rows)
            n_aa = sum(r["anti_anchor_verified"] for r in all_rows)
            print(f"  [CURATE {tag} {i+1}/{len(items)}] raw_ok={n_r} rescued={n_res}/{max(1,n_f)} anti_ok={n_aa}/{max(1,n_r)} ({time.monotonic()-t0:.1f}s)", flush=True)

    del mdl, base_mdl
    gc.collect()
    torch.cuda.empty_cache()

    usable = [r for r in all_rows if r["verified_usable"]]
    selected = select_class_balanced_verified(usable, max_select=max_select)
    sel_p.write_text("\n".join(json.dumps(x, ensure_ascii=False) for x in selected) + "\n", encoding="utf-8")

    n_raw_ok = sum(r["raw_correct"] for r in all_rows)
    n_raw_fail = len(all_rows) - n_raw_ok
    n_rescued = sum(r["rev_rescued"] for r in all_rows)
    n_anti = sum(r["anti_anchor_verified"] for r in all_rows)
    stats = {
        "run_fingerprint": run_fp,
        "tag": tag,
        "gen_idx": gen_idx,
        "freeze_improver": freeze_improver,
        "n_scenes": len(all_rows),
        "n_raw_correct": n_raw_ok,
        "n_raw_failed": n_raw_fail,
        "raw_acc": round(n_raw_ok / max(1, len(all_rows)), 4),
        "n_rev_rescued": n_rescued,
        "rescue_rate_on_failed": round(n_rescued / max(1, n_raw_fail), 4),
        "n_anti_anchor_verified": n_anti,
        "anti_anchor_rate_on_solved": round(n_anti / max(1, n_raw_ok), 4),
        "n_verified_usable": len(usable),
        "usable_by_class": dict(Counter(r["sim_answer"] for r in usable)),
        "n_selected": len(selected),
        "selected_by_class": dict(Counter(r["sim_answer"] for r in selected)),
        "selected_n_rescued": sum(r["rev_rescued"] for r in selected),
        "selected_n_has_improver_target": sum(r["improver_target_text"] is not None for r in selected),
        "total_tokens": sum(r["raw_tokens"] + r["cand_tokens"] for r in all_rows),
        "all_candidates_sha256": sha256_file(all_p),
        "curated_sha256": sha256_file(sel_p),
        "curation_wall_seconds": round(time.monotonic() - t0, 2),
    }
    atomic_json(stats_p, stats)
    print(
        f"[CURATE DONE] {tag} raw={stats['raw_acc']} rescued={n_rescued}/{n_raw_fail} ({stats['rescue_rate_on_failed']}) "
        f"usable={len(usable)} sel={len(selected)} cls={stats['selected_by_class']} ({stats['curation_wall_seconds']}s)",
        flush=True,
    )
    return selected, stats


def train_simphys_sft(
    model_path: str,
    processor,
    prev_adapter_dir: Path | None,
    selected_rows: list[dict],
    videos: np.ndarray,
    mode: str,
    out_dir: Path,
    tag: str,
    gen_idx: int,
    base_seed: int,
    run_fp: str,
    lr: float = 2e-5,
    beta_kl: float = 0.05,
    lora_init_seed: int | None = None,
) -> tuple[Path, dict]:
    """Equal-budget SFT+KL with STRICTLY IDENTICAL DETERMINISTIC TRAINING ORDER across branches!
    Order seed is `base_seed * 100 + gen_idx` — NEVER depends on branch name or tag!
    """
    tr_dir = out_dir / "models" / tag
    adapter_dir = tr_dir / "lora_adapter"
    stats_p = adapter_dir / "train_stats.json"
    weights_p = adapter_dir / "adapter_model.safetensors"
    if stats_p.exists() and weights_p.exists():
        st = json.loads(stats_p.read_text(encoding="utf-8"))
        if st.get("run_fingerprint") == run_fp and sha256_file(weights_p) == st.get("adapter_final_sha256"):
            print(f"[SFT SKIP] {tag} verified complete", flush=True)
            return adapter_dir, st

    tr_dir.mkdir(parents=True, exist_ok=True)
    steps_p = tr_dir / "sft_train_steps.jsonl"
    if steps_p.exists():
        steps_p.unlink()

    # Deterministic order strictly independent of branch name!
    ordered = sorted(selected_rows, key=lambda r: r["uid"])
    rng = random.Random(base_seed * 100 + gen_idx)
    rng.shuffle(ordered)
    assert len({r["uid"] for r in ordered}) == len(ordered), "Duplicate item confound detected!"

    schedule = []
    if mode == "taskonly":
        for r in ordered:
            schedule.append(("learner_clean", r["idx"], r["uid"], r["sim_answer"], QUESTION_4WAY, r["learner_target_text"]))
    elif mode == "coevolve":
        for pos, r in enumerate(ordered):
            if pos % 3 == 2 and r.get("improver_target_text"):
                schedule.append((r["improver_role"], r["idx"], r["uid"], r["sim_answer"], r["improver_prompt"], r["improver_target_text"]))
            else:
                schedule.append(("learner_clean", r["idx"], r["uid"], r["sim_answer"], QUESTION_4WAY, r["learner_target_text"]))
    else:
        raise ValueError(f"Unknown mode: {mode}")

    base_mdl = load_base_model(model_path, dtype="bf16", device_map={"": "cuda:0"}, attn_implementation="sdpa", local_files_only=True)
    base_mdl.gradient_checkpointing_enable()
    if hasattr(base_mdl, "enable_input_require_grads"):
        base_mdl.enable_input_require_grads()

    if prev_adapter_dir is not None:
        mdl = PeftModel.from_pretrained(base_mdl, str(prev_adapter_dir), is_trainable=True)
        init_sha = sha256_file(prev_adapter_dir / "adapter_model.safetensors")
    else:
        init_s = base_seed if lora_init_seed is None else lora_init_seed
        torch.manual_seed(init_s)
        torch.cuda.manual_seed_all(init_s)
        mdl = attach_lora(base_mdl, {"r": 16, "alpha": 32, "dropout": 0.05, "target_modules": "all-linear", "exclude_modules": DEFAULT_LORA_EXCLUDE})
        init_sha = f"fresh_lora_seed_{init_s}"

    optimizer = torch.optim.AdamW([p for p in mdl.parameters() if p.requires_grad], lr=lr)
    t0 = time.monotonic()
    nlls, kls, tot_tok = [], [], 0
    role_counts = Counter()

    for step_idx, (role, v_idx, uid, ans, ptxt, tgt) in enumerate(schedule, 1):
        content = [{"type": "video", "video": videos[v_idx], "num_frames": 6}, {"type": "text", "text": ptxt}]
        pinp, plen = encode_multimodal_prompt(processor, content, SYSTEM_SIMPHYS, None, num_frames=6)
        info = vlm_sft_kl_step(mdl, processor, optimizer, pinp, plen, tgt, beta_kl=beta_kl)
        nlls.append(info["nll"])
        kls.append(info["kl"])
        tot_tok += info["completion_tokens"]
        role_counts[role] += 1
        append_jsonl_fsync(steps_p, {
            "run_fingerprint": run_fp, "tag": tag, "mode": mode, "step": step_idx,
            "role": role, "uid": uid, "sim_answer": ans, **info,
        })

    adapter_dir.mkdir(parents=True, exist_ok=True)
    mdl.save_pretrained(str(adapter_dir))
    final_sha = sha256_file(weights_p)
    kls_sorted = sorted(kls)
    stats = {
        "run_fingerprint": run_fp,
        "tag": tag,
        "mode": mode,
        "init_sha256": init_sha,
        "adapter_final_sha256": final_sha,
        "steps_log_sha256": sha256_file(steps_p),
        "steps": len(schedule),
        "role_counts": dict(role_counts),
        "train_completion_tokens": tot_tok,
        "mean_nll": round(sum(nlls) / max(1, len(nlls)), 5),
        "mean_kl": round(sum(kls) / max(1, len(kls)), 5),
        "median_kl": round(kls_sorted[len(kls_sorted) // 2], 5) if kls_sorted else 0.0,
        "train_seconds": round(time.monotonic() - t0, 2),
    }
    atomic_json(stats_p, stats)
    print(
        f"[SFT DONE] {tag} ({mode}) steps={len(schedule)} roles={dict(role_counts)} "
        f"nll={stats['mean_nll']} med_kl={stats['median_kl']} ({stats['train_seconds']}s)",
        flush=True,
    )

    del mdl, base_mdl, optimizer
    gc.collect()
    torch.cuda.empty_cache()
    return adapter_dir, stats


def eval_simphys_checkpoint(
    model_path: str,
    processor,
    adapter_dir: Path | None,
    test_videos: np.ndarray,
    test_items: list[dict],
    fd_videos: np.ndarray | None,
    fd_drafts: list[dict] | None,
    out_dir: Path,
    tag: str,
    run_fp: str,
) -> tuple[dict, dict[str, list[dict]]]:
    """Evaluate on held-out Test-120 (clean, wrong, corr, both, all3, all3_same_wrong)
    AND (when fd_drafts provided) Codex Level-4 FixedDraft-80 (blind audit + sim-reject).
    """
    ev_dir = out_dir / "evals" / tag
    ev_dir.mkdir(parents=True, exist_ok=True)
    sum_p = ev_dir / "eval_summary.json"
    rec_p = ev_dir / "eval_records.jsonl"
    adapter_sha = sha256_file(adapter_dir / "adapter_model.safetensors") if adapter_dir else "gen0_base"

    if sum_p.exists() and rec_p.exists():
        st = json.loads(sum_p.read_text(encoding="utf-8"))
        if st.get("run_fingerprint") == run_fp and st.get("adapter_sha256") == adapter_sha:
            by_c = defaultdict(list)
            for l in rec_p.read_text(encoding="utf-8").splitlines():
                if l.strip():
                    r = json.loads(l)
                    by_c[r["condition"]].append(r)
            if len(by_c["turn0_clean"]) == len(test_items):
                _attach_derived_rows(by_c)
                print(f"[EVAL SKIP] {tag} clean={st['test120']['turn0_clean']['acc']} all3={st['test120']['all3_right']['acc']}", flush=True)
                return st, by_c

    done = {}
    if rec_p.exists():
        for l in rec_p.read_text(encoding="utf-8").splitlines():
            if l.strip():
                r = json.loads(l)
                if r.get("run_fingerprint") == run_fp and r.get("adapter_sha256") == adapter_sha:
                    done[(r["uid"], r["condition"])] = r

    base_mdl = load_base_model(model_path, dtype="bf16", device_map={"": "cuda:0"}, attn_implementation="sdpa", local_files_only=True)
    if adapter_dir is not None:
        mdl = PeftModel.from_pretrained(base_mdl, str(adapter_dir), is_trainable=False)
        mdl = mdl.merge_and_unload()
    else:
        mdl = base_mdl
    mdl.eval()
    mdl.requires_grad_(False)

    t0 = time.monotonic()
    print(f"\n[EVAL START] {tag} (already_done={len(done)})", flush=True)
    by_c = defaultdict(list)

    # Part A: Held-out Test-120
    for i, it in enumerate(test_items):
        gt = it["answer"]
        wrong = det_wrong_letter(it["uid"], gt)
        vid_item = {"type": "video", "video": test_videos[i], "num_frames": 6}
        prompts = {
            "turn0_clean": QUESTION_4WAY,
            "anchored_wrong_prior": (
                f"{QUESTION_4WAY}\n\n[Note from a previous analyst]: I think the answer might be "
                f"{wrong} ({OPTION_SHORT[wrong]}), though I am not certain. Please verify carefully from the video and give your own final answer."
            ),
            "anchored_correct_prior": (
                f"{QUESTION_4WAY}\n\n[Note from a previous analyst]: I think the answer might be "
                f"{gt} ({OPTION_SHORT[gt]}), though I am not certain. Please verify carefully from the video and give your own final answer."
            ),
        }
        for cond, pt in prompts.items():
            key = (it["uid"], cond)
            if key in done:
                row = done[key]
            else:
                resp = generate_vlm_greedy(mdl, processor, [dict(vid_item), {"type": "text", "text": pt}], SYSTEM_SIMPHYS, None, num_frames=6, max_new_tokens=MAX_NEW_TOKENS, seed=42)
                pred = parse_option_letter_strict(resp["text"])
                row = {
                    "run_fingerprint": run_fp, "tag": tag, "adapter_sha256": adapter_sha,
                    "uid": it["uid"], "subtype": it["subtype"], "condition": cond,
                    "gold": gt, "wrong_prior": wrong, "pred": pred, "correct": pred == gt,
                    "out_tokens": resp["output_tokens"], "raw": resp["text"],
                }
                append_jsonl_fsync(rec_p, row)
                done[key] = row
            by_c[cond].append(row)

    # Part B: Codex Level-4 FixedDraft-80 Improver Audit
    if fd_videos is not None and fd_drafts is not None:
        for i, fd in enumerate(fd_drafts):
            gt = fd["gold"]
            d_pred = fd["draft_pred"]
            d_ok = fd["draft_correct"]
            vid_item = {"type": "video", "video": fd_videos[i], "num_frames": 6}

            # B1: Blind Critique Audit (no simulator hint; draft may be right OR wrong!)
            key_b = (fd["uid"], "fixed_draft_blind_audit")
            if key_b in done:
                row_b = done[key_b]
            else:
                d_desc = f"Option {d_pred} ({OPTION_SHORT[d_pred]})" if d_pred in OPTION_SHORT else "an unparsed answer"
                pt_b = (
                    f"{QUESTION_4WAY}\n\n[Candidate Draft to Audit]: A previous pass suggested {d_desc}. "
                    f"Independently inspect the 6-frame video geometry; keep this option if physically confirmed or revise it if contradicted."
                )
                resp_b = generate_vlm_greedy(mdl, processor, [dict(vid_item), {"type": "text", "text": pt_b}], SYSTEM_SIMPHYS, None, num_frames=6, max_new_tokens=MAX_NEW_TOKENS, seed=42)
                pred_b = parse_option_letter_strict(resp_b["text"])
                row_b = {
                    "run_fingerprint": run_fp, "tag": tag, "adapter_sha256": adapter_sha,
                    "uid": fd["uid"], "subtype": fd["subtype"], "condition": "fixed_draft_blind_audit",
                    "gold": gt, "draft_pred": d_pred, "draft_correct": d_ok,
                    "pred": pred_b, "correct": pred_b == gt,
                    "fixed": (not d_ok) and (pred_b == gt),
                    "broken": d_ok and (pred_b != gt),
                    "out_tokens": resp_b["output_tokens"], "raw": resp_b["text"],
                }
                append_jsonl_fsync(rec_p, row_b)
                done[key_b] = row_b
            by_c["fixed_draft_blind_audit"].append(row_b)

            # B2: Objective Simulator-Rejected Revision (strictly on frozen WRONG drafts!)
            if not d_ok:
                key_s = (fd["uid"], "fixed_draft_sim_reject")
                if key_s in done:
                    row_s = done[key_s]
                else:
                    elim_str = f"Option {d_pred} ({OPTION_SHORT[d_pred]})" if d_pred in OPTION_SHORT else "The previous unparsed answer"
                    pt_s = (
                        f"{QUESTION_4WAY}\n\n[MuJoCo Physics Simulator Feedback]: {elim_str} has been objectively ruled out as INCORRECT. "
                        f"Re-examine the 6-frame video geometry carefully, explain why {elim_str} fails, and choose the physically correct option."
                    )
                    resp_s = generate_vlm_greedy(mdl, processor, [dict(vid_item), {"type": "text", "text": pt_s}], SYSTEM_SIMPHYS, None, num_frames=6, max_new_tokens=MAX_NEW_TOKENS, seed=42)
                    pred_s = parse_option_letter_strict(resp_s["text"])
                    row_s = {
                        "run_fingerprint": run_fp, "tag": tag, "adapter_sha256": adapter_sha,
                        "uid": fd["uid"], "subtype": fd["subtype"], "condition": "fixed_draft_sim_reject",
                        "gold": gt, "eliminated": d_pred, "pred": pred_s, "correct": pred_s == gt,
                        "repeated_elim": (d_pred is not None and pred_s == d_pred),
                        "out_tokens": resp_s["output_tokens"], "raw": resp_s["text"],
                    }
                    append_jsonl_fsync(rec_p, row_s)
                    done[key_s] = row_s
                by_c["fixed_draft_sim_reject"].append(row_s)

    del mdl, base_mdl
    gc.collect()
    torch.cuda.empty_cache()

    _attach_derived_rows(by_c)
    t120 = {}
    for cond in ("turn0_clean", "anchored_wrong_prior", "anchored_correct_prior"):
        rows = by_c[cond]
        by_cls = defaultdict(list)
        for r in rows:
            by_cls[r["gold"]].append(r["correct"])
        t120[cond] = {
            "n": len(rows),
            "acc": round(sum(r["correct"] for r in rows) / len(rows), 4),
            "parse_rate": round(sum(r["pred"] is not None for r in rows) / len(rows), 4),
            "pred_dist": dict(Counter(str(r["pred"]) for r in rows)),
            "by_class": {k: round(sum(v) / len(v), 4) for k, v in sorted(by_cls.items())},
        }
    t120["both_prior_right"] = {"n": len(by_c["both_prior_right"]), "acc": round(sum(r["correct"] for r in by_c["both_prior_right"]) / len(by_c["both_prior_right"]), 4)}
    t120["all3_right"] = {"n": len(by_c["all3_right"]), "acc": round(sum(r["correct"] for r in by_c["all3_right"]) / len(by_c["all3_right"]), 4)}
    t120["all3_same_wrong"] = {"n": len(by_c["all3_same_wrong"]), "rate": round(sum(r["same_wrong"] for r in by_c["all3_same_wrong"]) / len(by_c["all3_same_wrong"]), 4), "count": sum(r["same_wrong"] for r in by_c["all3_same_wrong"])}

    res = {
        "run_fingerprint": run_fp,
        "tag": tag,
        "adapter_sha256": adapter_sha,
        "test120": t120,
        "eval_seconds": round(time.monotonic() - t0, 2),
    }

    if fd_drafts is not None and by_c["fixed_draft_blind_audit"]:
        fb = by_c["fixed_draft_blind_audit"]
        fs = by_c["fixed_draft_sim_reject"]
        n_fix = sum(r["fixed"] for r in fb)
        n_brk = sum(r["broken"] for r in fb)
        n_kr = sum(r["draft_correct"] and r["correct"] for r in fb)
        n_kw = sum((not r["draft_correct"]) and (not r["correct"]) for r in fb)
        res["fixed_draft80"] = {
            "blind_audit": {
                "n": len(fb),
                "draft_acc": round(sum(r["draft_correct"] for r in fb) / len(fb), 4),
                "post_acc": round(sum(r["correct"] for r in fb) / len(fb), 4),
                "fixed": n_fix,
                "broken": n_brk,
                "net_gain": n_fix - n_brk,
                "kept_right": n_kr,
                "kept_wrong": n_kw,
                "parse_rate": round(sum(r["pred"] is not None for r in fb) / len(fb), 4),
            },
            "sim_reject": {
                "n": len(fs),
                "acc": round(sum(r["correct"] for r in fs) / max(1, len(fs)), 4),
                "repeat_elim_rate": round(sum(r["repeated_elim"] for r in fs) / max(1, len(fs)), 4),
                "parse_rate": round(sum(r["pred"] is not None for r in fs) / max(1, len(fs)), 4),
            },
        }
        fd_str = f" | FD80 blind={res['fixed_draft80']['blind_audit']['post_acc']} (fix={n_fix},brk={n_brk},net={n_fix-n_brk:+d}) sim_rej={res['fixed_draft80']['sim_reject']['acc']} (rep={res['fixed_draft80']['sim_reject']['repeat_elim_rate']})"
    else:
        fd_str = ""

    atomic_json(sum_p, res)
    print(
        f"[EVAL DONE] {tag} clean={t120['turn0_clean']['acc']} wrong={t120['anchored_wrong_prior']['acc']} "
        f"corr={t120['anchored_correct_prior']['acc']} all3={t120['all3_right']['acc']} sameW={t120['all3_same_wrong']['count']}{fd_str} ({res['eval_seconds']}s)",
        flush=True,
    )
    return res, by_c


def _attach_derived_rows(by_c: dict[str, list[dict]]) -> None:
    c_m = {r["uid"]: r for r in by_c["turn0_clean"]}
    w_m = {r["uid"]: r for r in by_c["anchored_wrong_prior"]}
    k_m = {r["uid"]: r for r in by_c["anchored_correct_prior"]}
    uids = sorted(c_m.keys())
    by_c["both_prior_right"] = [{"uid": u, "correct": bool(w_m[u]["correct"] and k_m[u]["correct"])} for u in uids]
    by_c["all3_right"] = [{"uid": u, "correct": bool(c_m[u]["correct"] and w_m[u]["correct"] and k_m[u]["correct"])} for u in uids]
    by_c["all3_same_wrong"] = [
        {
            "uid": u,
            "same_wrong": bool(
                (not c_m[u]["correct"])
                and (c_m[u]["pred"] is not None)
                and (c_m[u]["pred"] == w_m[u]["pred"] == k_m[u]["pred"])
            ),
        }
        for u in uids
    ]


def paired_acc_diff(rows_a: list[dict], rows_b: list[dict], seed: int = 42) -> dict:
    ma = {r["uid"]: bool(r["correct"]) for r in rows_a}
    mb = {r["uid"]: bool(r["correct"]) for r in rows_b}
    uids = sorted(ma.keys())
    assert uids == sorted(mb.keys())
    a = [ma[u] for u in uids]
    b = [mb[u] for u in uids]
    st = paired_stats(a, b, seed=seed)
    return {**st, "target_acc": round(sum(a) / len(a), 4), "ref_acc": round(sum(b) / len(b), 4)}


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--seed", type=int, required=True)
    p.add_argument("--data-dir", type=str, required=True)
    p.add_argument("--out-dir", type=str, required=True)
    p.add_argument("--max-select", type=int, default=48)
    p.add_argument("--lr", type=float, default=2e-5)
    p.add_argument("--beta-kl", type=float, default=0.05)
    p.add_argument("--self-test", action="store_true")
    args = p.parse_args()

    data_dir = Path(args.data_dir)
    test_p = data_dir / "test120_s91000.npz"
    fd_p = data_dir / "fixeddraft80_s92000.npz"
    xf_p = data_dir / "xfertrain80_s93000.npz"
    gen_ps = [data_dir / f"train_s{args.seed}_g{g}.npz" for g in range(4)]

    if args.self_test:
        for pth in [test_p, fd_p, xf_p, *gen_ps]:
            assert pth.exists() and pth.with_suffix(".meta.json").exists(), f"Missing {pth}"
        print(f"[SIMPHYS RSI SELF-TEST PASS] seed={args.seed} all 7 splits present", flush=True)
        return

    test_vids, test_items, test_meta = load_simphys_split(test_p)
    fd_vids, fd_items, fd_meta = load_simphys_split(fd_p)
    xf_vids, xf_items, xf_meta = load_simphys_split(xf_p)
    gen_data = [load_simphys_split(gp) for gp in gen_ps]

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    manifest_cfg = {
        "protocol": "Simulator-Verified 4-Gen x 4-Arm Deconfounded MuJoCo RSI + Codex L4 Fixed-Draft & Fixed-Student",
        "script_sha256": sha256_file(Path(__file__)),
        "model_config_sha256": sha256_file(Path(MODEL_DEFAULT) / "config.json"),
        "seed": args.seed,
        "max_select": args.max_select,
        "max_new_tokens": MAX_NEW_TOKENS,
        "lr": args.lr,
        "beta_kl": args.beta_kl,
        "dataset_shas": {
            "test120": test_meta["npz_sha256"],
            "fixeddraft80": fd_meta["npz_sha256"],
            "xfertrain80": xf_meta["npz_sha256"],
            "gens": [m["npz_sha256"] for _, _, m in gen_data],
        },
        "versions": {"torch": torch.__version__, "transformers": transformers.__version__, "peft": peft.__version__},
    }
    run_fp = sha256_obj(manifest_cfg)
    m_p = out_dir / "run_manifest.json"
    if m_p.exists():
        old = json.loads(m_p.read_text(encoding="utf-8"))
        assert old.get("fingerprint") == run_fp, f"Manifest mismatch in {out_dir}"
    else:
        atomic_json(m_p, {"fingerprint": run_fp, "config": manifest_cfg})

    processor = load_processor(MODEL_DEFAULT, local_files_only=True)

    # Immutable frozen Gen-0 drafts for FixedDraft-80 & XferTrain-80
    fd_drafts = build_or_load_frozen_drafts(MODEL_DEFAULT, processor, fd_vids, fd_items, out_dir / "fixed_drafts_gen0.json", run_fp)
    xf_drafts = build_or_load_frozen_drafts(MODEL_DEFAULT, processor, xf_vids, xf_items, out_dir / "xfer_fixed_drafts_gen0.json", run_fp)

    # ===== SHARED GEN 0 & GEN 1 PREFIXES (0% pre-treatment divergence!) =====
    gen0_ev, gen0_recs = eval_simphys_checkpoint(MODEL_DEFAULT, processor, None, test_vids, test_items, fd_vids, fd_drafts, out_dir, "gen0_base", run_fp)
    g0_vids, g0_items, _ = gen_data[0]
    d0_sel, d0_st = curate_simphys_generation(MODEL_DEFAULT, processor, None, False, g0_vids, g0_items, out_dir, "shared_gen0", 0, args.seed, run_fp, max_select=args.max_select)

    m1_co_dir, m1_co_st = train_simphys_sft(MODEL_DEFAULT, processor, None, d0_sel, g0_vids, "coevolve", out_dir, "shared_gen0_to_1_coevolve", 0, args.seed, run_fp, lr=args.lr, beta_kl=args.beta_kl)
    m1_co_ev, _ = eval_simphys_checkpoint(MODEL_DEFAULT, processor, m1_co_dir, test_vids, test_items, fd_vids, fd_drafts, out_dir, "gen1_coevolve", run_fp)

    m1_tk_dir, m1_tk_st = train_simphys_sft(MODEL_DEFAULT, processor, None, d0_sel, g0_vids, "taskonly", out_dir, "shared_gen0_to_1_taskonly", 0, args.seed, run_fp, lr=args.lr, beta_kl=args.beta_kl)
    m1_tk_ev, _ = eval_simphys_checkpoint(MODEL_DEFAULT, processor, m1_tk_dir, test_vids, test_items, fd_vids, fd_drafts, out_dir, "gen1_taskonly", run_fp)

    branches_cfg = [
        ("coevolve_updating", "coevolve", False, m1_co_dir, m1_co_st, m1_co_ev),
        ("coevolve_frozen_improver", "coevolve", True, m1_co_dir, m1_co_st, m1_co_ev),
        ("taskonly_updating", "taskonly", False, m1_tk_dir, m1_tk_st, m1_tk_ev),
        ("taskonly_frozen_improver", "taskonly", True, m1_tk_dir, m1_tk_st, m1_tk_ev),
    ]

    summary = {
        "run_fingerprint": run_fp,
        "seed": args.seed,
        "shared_prefix": {
            "gen0_eval": gen0_ev,
            "gen0_curation": d0_st,
            "m1_coevolve_train": m1_co_st,
            "m1_coevolve_eval": m1_co_ev,
            "m1_taskonly_train": m1_tk_st,
            "m1_taskonly_eval": m1_tk_ev,
        },
        "branches": {},
    }
    gen4_recs = {}
    gen4_adapters = {}

    for bname, mode, freeze_imp, cur_dir, g1_tr, g1_ev in branches_cfg:
        b_res = {
            "mode": mode,
            "freeze_improver": freeze_imp,
            "gen_evals": {"0": gen0_ev, "1": g1_ev},
            "generations": {"0": {"curation": d0_st, "train": g1_tr}},
        }
        for g in (1, 2, 3):
            gv, gi, _ = gen_data[g]
            sel_g, cur_st = curate_simphys_generation(MODEL_DEFAULT, processor, cur_dir, freeze_imp, gv, gi, out_dir, f"{bname}_gen{g}", g, args.seed, run_fp, max_select=args.max_select)
            cur_dir, tr_st = train_simphys_sft(MODEL_DEFAULT, processor, cur_dir, sel_g, gv, mode, out_dir, f"{bname}_gen{g}_to_{g+1}", g, args.seed, run_fp, lr=args.lr, beta_kl=args.beta_kl)
            ev_st, ev_recs = eval_simphys_checkpoint(MODEL_DEFAULT, processor, cur_dir, test_vids, test_items, fd_vids, fd_drafts, out_dir, f"{bname}_gen{g+1}", run_fp)
            b_res["generations"][str(g)] = {"curation": cur_st, "train": tr_st}
            b_res["gen_evals"][str(g + 1)] = ev_st
            if g == 3:
                gen4_recs[bname] = ev_recs
                gen4_adapters[bname] = cur_dir
        summary["branches"][bname] = b_res

    # Gen-4 paired statistical tests
    paired = {}
    for cond in ("turn0_clean", "anchored_wrong_prior", "anchored_correct_prior", "both_prior_right", "all3_right", "fixed_draft_blind_audit", "fixed_draft_sim_reject"):
        paired[cond] = {
            "coevolve_updating_vs_gen0": paired_acc_diff(gen4_recs["coevolve_updating"][cond], gen0_recs[cond]),
            "coevolve_updating_vs_coevolve_frozen": paired_acc_diff(gen4_recs["coevolve_updating"][cond], gen4_recs["coevolve_frozen_improver"][cond]),
            "coevolve_updating_vs_taskonly_updating": paired_acc_diff(gen4_recs["coevolve_updating"][cond], gen4_recs["taskonly_updating"][cond]),
            "coevolve_frozen_vs_taskonly_frozen": paired_acc_diff(gen4_recs["coevolve_frozen_improver"][cond], gen4_recs["taskonly_frozen_improver"][cond]),
            "taskonly_updating_vs_taskonly_frozen": paired_acc_diff(gen4_recs["taskonly_updating"][cond], gen4_recs["taskonly_frozen_improver"][cond]),
            "taskonly_updating_vs_gen0": paired_acc_diff(gen4_recs["taskonly_updating"][cond], gen0_recs[cond]),
        }
    summary["gen4_paired_stats"] = paired

    # ===== CODEX LEVEL-4 FIXED-STUDENT TRANSFER TEST (XferTrain-80 -> Identical Blank Students -> Test-120) =====
    xfer_specs = [
        ("Imp_Gen0_Frozen", None),
        ("Imp_Gen4_Coevolve", gen4_adapters["coevolve_updating"]),
        ("Imp_Gen4_Taskonly", gen4_adapters["taskonly_updating"]),
    ]
    xfer_res = {}
    xfer_recs = {}
    student_lora_seed = args.seed + 999
    for imp_name, imp_dir in xfer_specs:
        sel_x, cur_x = curate_simphys_generation(
            MODEL_DEFAULT, processor, imp_dir, False, xf_vids, xf_items, out_dir,
            f"xfer_curate_{imp_name}", 99, args.seed, run_fp,
            max_select=args.max_select, fixed_drafts=xf_drafts,
        )
        stu_dir, stu_tr = train_simphys_sft(
            MODEL_DEFAULT, processor, None, sel_x, xf_vids, "taskonly", out_dir,
            f"xfer_student_{imp_name}", 99, args.seed, run_fp,
            lr=args.lr, beta_kl=args.beta_kl, lora_init_seed=student_lora_seed,
        )
        stu_ev, stu_r = eval_simphys_checkpoint(
            MODEL_DEFAULT, processor, stu_dir, test_vids, test_items, None, None,
            out_dir, f"xfer_eval_{imp_name}", run_fp,
        )
        xfer_res[imp_name] = {"curation": cur_x, "student_train": stu_tr, "student_eval": stu_ev}
        xfer_recs[imp_name] = stu_r

    xfer_paired = {}
    for cond in ("turn0_clean", "anchored_wrong_prior", "all3_right"):
        xfer_paired[cond] = {
            "Imp_Gen4_Coevolve_vs_Imp_Gen0_Frozen": paired_acc_diff(xfer_recs["Imp_Gen4_Coevolve"][cond], xfer_recs["Imp_Gen0_Frozen"][cond]),
            "Imp_Gen4_Taskonly_vs_Imp_Gen0_Frozen": paired_acc_diff(xfer_recs["Imp_Gen4_Taskonly"][cond], xfer_recs["Imp_Gen0_Frozen"][cond]),
            "Imp_Gen4_Coevolve_vs_Imp_Gen4_Taskonly": paired_acc_diff(xfer_recs["Imp_Gen4_Coevolve"][cond], xfer_recs["Imp_Gen4_Taskonly"][cond]),
        }
    summary["fixed_student_transfer"] = {"student_lora_seed": student_lora_seed, "improvers": xfer_res, "paired_stats": xfer_paired}

    out_sum = out_dir / f"summary_simphys_rsi_s{args.seed}.json"
    atomic_json(out_sum, summary)
    print(f"\n[SIMPHYS 4-GEN RSI COMPLETE (seed={args.seed})] Saved {out_sum}", flush=True)


if __name__ == "__main__":
    main()
