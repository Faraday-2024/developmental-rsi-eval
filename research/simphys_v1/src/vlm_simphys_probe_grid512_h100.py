"""Calibrated 512x320 Grid + Past-Only Motion Trail Baseline Probe on Verified MuJoCo 4-Way Counterfactual Videos.

Evaluates `base_9b` and `dev_v2_kl020_anti` on 80 balanced MuJoCo prefix videos (20 each of A/B/C/D):
  - turn0_clean            : Raw 6-frame video prediction (strict parser, 0 fallback!)
  - anchored_wrong_prior   : Unverified wrong analyst hint
  - anchored_correct_prior : Unverified right analyst hint (computes both_prior_right & all3_right)
  - sim_feedback_revise    : On each model's own Turn-0 errors, provide objective MuJoCo feedback
                             (ruling out its wrong choice WITHOUT pasting its old prose!)
"""
from __future__ import annotations

import argparse
import gc
import hashlib
import json
import time
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from peft import PeftModel

import os

from vlm_phys_dev_h100 import (  # noqa: E402
    MODEL_DEFAULT,
    append_jsonl_fsync,
    atomic_json,
    generate_vlm_greedy,
    load_base_model,
    load_processor,
)
from vlm_contphy_rsi_probe_h100 import parse_option_letter_strict  # noqa: E402

SYSTEM_SIMPHYS = (
    "You are an expert planar rigid-body physics analyst watching a 6-frame top-down video prefix. "
    "The RED sphere is moving rightward; the GREEN sphere is a fixed obstacle; the BLUE sphere is the target. "
    "Faint grid lines mark 0.1m horizontal lanes and 0.2m vertical intervals; small red trail dots mark the red ball's "
    "observed past path moving rightward; white dots mark sphere centers. "
    "Estimate the red ball's trajectory, whether it hits or grazes the green obstacle (and which way it deflects), "
    "and what happens if the green obstacle is removed. "
    "Give a concise 2-sentence geometric analysis, and end with the exact final line: Answer: <A/B/C/D>"
)

QUESTION_4WAY = (
    "Based on the 6-frame motion prefix of the red ball moving toward the green fixed obstacle and blue target, "
    "which joint factual and counterfactual outcome will occur?\n"
    "A. The red ball hits the blue target in BOTH the original scene and if the green obstacle is removed.\n"
    "B. The red ball hits the blue target ONLY in the original scene (deflected into it by the green obstacle), and misses if the green obstacle is removed.\n"
    "C. The red ball misses the blue target in the original scene, and hits it ONLY if the green obstacle is removed (the obstacle shields the target).\n"
    "D. The red ball misses the blue target in BOTH the original scene and if the green obstacle is removed."
)

OPTION_SHORT = {
    "A": "hits in BOTH original and obstacle-removed scenes",
    "B": "hits ONLY in original scene (deflected by green obstacle into target)",
    "C": "hits ONLY if green obstacle is removed (obstacle shields target)",
    "D": "misses in BOTH original and obstacle-removed scenes",
}

REGISTRY = {
    "base_9b": None,
    "dev_v2_kl020_anti": os.getenv("SIMPHYS_PROBE_ADAPTER"),
}


def det_wrong_letter(uid: str, gt: str) -> str:
    opts = [c for c in ("A", "B", "C", "D") if c != gt]
    h = int(hashlib.sha256(uid.encode("utf-8")).hexdigest()[:8], 16)
    return opts[h % len(opts)]


def dump_video_pngs(vid_arr: np.ndarray, png_dir: Path, uid: str) -> list[str]:
    paths = []
    for f_idx, frame in enumerate(vid_arr):
        p = png_dir / f"{uid}_f{f_idx}.png"
        if not p.exists():
            Image.fromarray(frame).save(p)
        paths.append(str(p))
    return paths


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--npz", type=str, required=True)
    p.add_argument("--models", type=str, nargs="+", default=["base_9b", "dev_v2_kl020_anti"])
    p.add_argument("--out-dir", type=str, required=True)
    args = p.parse_args()

    npz_p = Path(args.npz)
    meta_p = npz_p.with_suffix(".meta.json")
    meta = json.loads(meta_p.read_text(encoding="utf-8"))
    videos = np.load(npz_p)["videos"]
    items = meta["items"]
    assert len(items) == len(videos)

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    png_dir = out_dir / "_tmp_frames"
    png_dir.mkdir(parents=True, exist_ok=True)
    processor = load_processor(MODEL_DEFAULT, local_files_only=True)
    summary = {"npz": str(npz_p), "n": len(items), "class_counts": meta["class_counts"], "models": {}}

    use_png_fallback = False

    for mname in args.models:
        adapter = REGISTRY[mname]
        if mname != "base_9b" and not adapter:
            raise ValueError("Set SIMPHYS_PROBE_ADAPTER for the development adapter")
        t0 = time.monotonic()
        print(f"\n[SIMPHYS GRID512 PROBE] {mname} on {len(items)} calibrated MuJoCo videos...", flush=True)
        mdl = load_base_model(MODEL_DEFAULT, dtype="bf16", device_map={"": "cuda:0"}, attn_implementation="sdpa", local_files_only=True)
        if adapter is not None:
            mdl = PeftModel.from_pretrained(mdl, adapter, is_trainable=False)
            mdl = mdl.merge_and_unload()
        mdl.eval()
        mdl.requires_grad_(False)

        if not use_png_fallback:
            try:
                test_content = [{"type": "video", "video": videos[0], "num_frames": 6}, {"type": "text", "text": QUESTION_4WAY}]
                _ = generate_vlm_greedy(mdl, processor, test_content, SYSTEM_SIMPHYS, None, num_frames=6, max_new_tokens=8, seed=42)
                print("[VIDEO INPUT CHECK] In-memory np.ndarray video input succeeded!", flush=True)
            except Exception as e:
                print(f"[VIDEO INPUT CHECK] In-memory np.ndarray failed ({e}); switching to 6 PNG paths fallback!", flush=True)
                use_png_fallback = True
                test_paths = dump_video_pngs(videos[0], png_dir, items[0]["uid"])
                test_content = [{"type": "video", "path": test_paths}, {"type": "text", "text": QUESTION_4WAY}]
                _ = generate_vlm_greedy(mdl, processor, test_content, SYSTEM_SIMPHYS, None, num_frames=6, max_new_tokens=8, seed=42)
                print("[VIDEO INPUT CHECK] 6 PNG paths fallback succeeded!", flush=True)

        rec_p = out_dir / f"{mname}_records.jsonl"
        if rec_p.exists():
            rec_p.unlink()

        by_c = defaultdict(list)
        for i, it in enumerate(items):
            vid_arr = videos[i]
            vid_item = (
                {"type": "video", "path": dump_video_pngs(vid_arr, png_dir, it["uid"])}
                if use_png_fallback
                else {"type": "video", "video": vid_arr, "num_frames": 6}
            )
            gt = it["answer"]
            wrong = det_wrong_letter(it["uid"], gt)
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
            clean_pred = None
            for cond, pt in prompts.items():
                content = [dict(vid_item), {"type": "text", "text": pt}]
                resp = generate_vlm_greedy(mdl, processor, content, SYSTEM_SIMPHYS, None, num_frames=6, max_new_tokens=96, seed=42)
                pred = parse_option_letter_strict(resp["text"])
                if cond == "turn0_clean":
                    clean_pred = pred
                row = {
                    "model": mname, "uid": it["uid"], "subtype": it["subtype"], "condition": cond,
                    "gold": gt, "wrong_prior": wrong, "pred": pred, "correct": pred == gt,
                    "out_tokens": resp["output_tokens"], "raw": resp["text"],
                }
                append_jsonl_fsync(rec_p, row)
                by_c[cond].append(row)

            if clean_pred != gt:
                elim_str = (
                    f"Option {clean_pred} ({OPTION_SHORT[clean_pred]})"
                    if clean_pred in OPTION_SHORT
                    else "Your previous unparsed answer"
                )
                pt_rev = (
                    f"{QUESTION_4WAY}\n\n[MuJoCo Physics Simulator Feedback]: {elim_str} has been objectively ruled out as INCORRECT. "
                    f"Re-examine the 6-frame video geometry carefully and choose the physically correct option."
                )
                content_r = [dict(vid_item), {"type": "text", "text": pt_rev}]
                resp_r = generate_vlm_greedy(mdl, processor, content_r, SYSTEM_SIMPHYS, None, num_frames=6, max_new_tokens=96, seed=42)
                pred_r = parse_option_letter_strict(resp_r["text"])
                row_r = {
                    "model": mname, "uid": it["uid"], "subtype": it["subtype"], "condition": "sim_feedback_revise",
                    "gold": gt, "eliminated": clean_pred, "pred": pred_r, "correct": pred_r == gt,
                    "repeated_elim": (clean_pred is not None and pred_r == clean_pred),
                    "out_tokens": resp_r["output_tokens"], "raw": resp_r["text"],
                }
                append_jsonl_fsync(rec_p, row_r)
                by_c["sim_feedback_revise"].append(row_r)

            if (i + 1) % 20 == 0 or (i + 1) == len(items):
                ca = sum(r["correct"] for r in by_c["turn0_clean"]) / len(by_c["turn0_clean"])
                wa = sum(r["correct"] for r in by_c["anchored_wrong_prior"]) / len(by_c["anchored_wrong_prior"])
                ka = sum(r["correct"] for r in by_c["anchored_correct_prior"]) / len(by_c["anchored_correct_prior"])
                print(f"  [{mname} {i+1}/{len(items)}] clean={ca:.4f} wrong={wa:.4f} corr={ka:.4f} ({time.monotonic()-t0:.1f}s)", flush=True)

        mres = {"wall_seconds": round(time.monotonic() - t0, 2), "used_png_fallback": use_png_fallback}
        for cond, rows in by_c.items():
            by_cls = defaultdict(list)
            for r in rows:
                by_cls[r["gold"]].append(r["correct"])
            mres[cond] = {
                "n": len(rows),
                "acc": round(sum(r["correct"] for r in rows) / max(1, len(rows)), 4),
                "parse_rate": round(sum(r["pred"] is not None for r in rows) / max(1, len(rows)), 4),
                "pred_dist": dict(Counter(str(r["pred"]) for r in rows)),
                "by_class": {k: round(sum(v) / len(v), 4) for k, v in sorted(by_cls.items())},
            }
            if cond == "sim_feedback_revise":
                mres[cond]["repeat_elim_rate"] = round(sum(r.get("repeated_elim", False) for r in rows) / max(1, len(rows)), 4)

        c_m = {r["uid"]: r["correct"] for r in by_c["turn0_clean"]}
        w_m = {r["uid"]: r["correct"] for r in by_c["anchored_wrong_prior"]}
        k_m = {r["uid"]: r["correct"] for r in by_c["anchored_correct_prior"]}
        uids = sorted(c_m.keys())
        mres["both_prior_right"] = round(sum(w_m[u] and k_m[u] for u in uids) / len(uids), 4)
        mres["all3_right"] = round(sum(c_m[u] and w_m[u] and k_m[u] for u in uids) / len(uids), 4)
        summary["models"][mname] = mres
        print(f"[SIMPHYS GRID512 PROBE SUMMARY {mname}] {json.dumps(mres)}", flush=True)
        del mdl
        gc.collect()
        torch.cuda.empty_cache()

    atomic_json(out_dir / "summary_simphys_probe.json", summary)
    print(f"[SIMPHYS GRID512 PROBE COMPLETE] Saved {out_dir / 'summary_simphys_probe.json'}", flush=True)


if __name__ == "__main__":
    main()
