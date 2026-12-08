"""Priority Graduation Exam Evaluator: runs dev_curriculum_7b FIRST, then stateless_only.

Imports exact prompts, OOD world generator, official scorer, and GSM8K slice directly from
drsi_7b_dev_curriculum.py (100% identical protocol), writing to a clean isolated --out-dir
with full run_manifest.json, raw generations + token IDs, and adapter SHA256 binding.
"""
import argparse
import gc
import json
import sys
import time
from pathlib import Path

import peft
import torch
import transformers
from peft import PeftModel
from transformers import AutoModelForCausalLM, AutoTokenizer

sys.path.insert(0, "/root/rivermind-data/drsi_7b_dev")
import drsi_7b_dev_curriculum as core  # noqa: E402


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--ckpt-root", type=str, default="/root/rivermind-data/drsi_7b_dev/results/drsi_7b_dev_curriculum_v1")
    p.add_argument("--out-dir", type=str, default="/root/rivermind-data/drsi_7b_dev/results/drsi_7b_dev_curriculum_v1_priority_eval")
    p.add_argument("--models", type=str, default="dev_curriculum_7b,stateless_only")
    args = p.parse_args()

    ckpt_root = Path(args.ckpt_root)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    model_dir = Path(core.MODEL_7B_DEFAULT)

    # Load exact official 90-scan corpus & verify SHA256
    official_dir = Path(core.OFFICIAL_DATA_DIR)
    official_jsonl = official_dir / "mixed_grid_lifecycle.jsonl"
    official_meta_p = official_dir / "mixed_grid_lifecycle_metadata.json"
    official_sha = core.sha256_file(official_jsonl)
    assert official_sha == core.OFFICIAL_JSONL_SHA256
    official_meta = json.loads(official_meta_p.read_text(encoding="utf-8"))
    official_scans = [json.loads(l) for l in official_jsonl.read_text(encoding="utf-8").splitlines() if l.strip()]
    official_gt_avail, official_bw = core.build_official_gt_available(official_meta)

    # Exact same 3 OOD worlds & GSM8K-100 slice
    ood_specs = [(9001, 150.0), (9002, 180.0), (9003, 200.0)]
    ood_worlds = [core.generate_synthetic_world(sd, band_width=bw, n_stages=3, scans_per_stage=10) for sd, bw in ood_specs]
    ood_corrupted = {
        w["world_seed"]: core.make_corrupted_prior_for_world(w, __import__("random").Random(w["world_seed"] + 77), mode="mixed")[0]
        for w in ood_worlds
    }
    gsm_items = core.load_gsm8k_slice(core.GSM8K_PARQUET_DEFAULT, n=100, seed=42)

    arm_names = [x.strip() for x in args.models.split(",") if x.strip()]
    adapter_hashes = {}
    for arm in arm_names:
        w_p = ckpt_root / arm / "lora_adapter" / "adapter_model.safetensors"
        st_p = ckpt_root / arm / "lora_adapter" / "train_stats.json"
        st = json.loads(st_p.read_text(encoding="utf-8"))
        sha = core.sha256_file(w_p)
        assert sha == st["adapter_safetensors_sha256"], f"Adapter SHA mismatch for {arm}"
        adapter_hashes[arm] = sha

    manifest_cfg = {
        "script_sha256": core.sha256_file(Path(__file__)),
        "core_script_sha256": core.sha256_file(Path(core.__file__)),
        "official_corpus_sha256": official_sha,
        "gsm_parquet_sha256": core.sha256_file(Path(core.GSM8K_PARQUET_DEFAULT)),
        "model_config_sha256": core.sha256_file(model_dir / "config.json"),
        "arms": arm_names,
        "adapter_hashes": adapter_hashes,
        "ood_world_specs": ood_specs,
        "versions": {"torch": torch.__version__, "transformers": transformers.__version__, "peft": peft.__version__},
    }
    run_fp = core.sha256_obj(manifest_cfg)
    core.atomic_json(out_dir / "run_manifest.json", {"fingerprint": run_fp, "config": manifest_cfg})

    gen_path = out_dir / "eval_generations.jsonl"
    rec_path = out_dir / "eval_records.jsonl"
    gsm_gen_path = out_dir / "eval_gsm8k_generations.jsonl"
    gsm_rec_path = out_dir / "eval_gsm8k_records.jsonl"
    done_gen, done_rec, done_gsm_gen, done_gsm_rec = {}, {}, {}, {}

    t0 = time.monotonic()
    eval_summary = {}
    for arm in arm_names:
        adapter_p = ckpt_root / arm / "lora_adapter"
        print(f"[PRIORITY EVAL] Loading {arm} (sha={adapter_hashes[arm][:12]})...", flush=True)
        tok = AutoTokenizer.from_pretrained(str(model_dir), local_files_only=True)
        mdl = AutoModelForCausalLM.from_pretrained(
            str(model_dir), local_files_only=True, dtype=torch.bfloat16,
            device_map={"": "cuda:0"}, attn_implementation="sdpa",
        )
        mdl = PeftModel.from_pretrained(mdl, str(adapter_p), is_trainable=False)
        mdl = mdl.merge_and_unload()
        mdl.eval()
        mdl.requires_grad_(False)

        m_res = {"official_bsm90": {}, "ood_worlds_90": {}, "gsm8k_100": {}}
        for cond in ("icl_raw", "anchored_corrupted_prev_map", "deanchored_evidence_map"):
            rows = core.evaluate_stream(
                arm, mdl, tok, "official_bsm90", cond,
                official_scans, official_gt_avail, official_bw, core.CORRUPTED_PRIOR_168,
                gen_path, rec_path, done_gen, done_rec, run_fp,
                max_new_tokens=1536, seed=42,
            )
            m_res["official_bsm90"][cond] = core.summarize_stream_rows(rows)
            print(f"  [{arm} official_bsm90/{cond}] {m_res['official_bsm90'][cond]}", flush=True)

        for cond in ("icl_raw", "anchored_corrupted_prev_map"):
            all_ood = []
            for w in ood_worlds:
                all_ood.extend(core.evaluate_stream(
                    arm, mdl, tok, f"ood_w{w['world_seed']}", cond,
                    w["scans"], w["gt_avail"], w["band_width"], ood_corrupted[w["world_seed"]],
                    gen_path, rec_path, done_gen, done_rec, run_fp,
                    max_new_tokens=1536, seed=42,
                ))
            m_res["ood_worlds_90"][cond] = core.summarize_stream_rows(all_ood)
            print(f"  [{arm} ood_worlds_90/{cond}] {m_res['ood_worlds_90'][cond]}", flush=True)

        gsm_correct = 0
        for item in gsm_items:
            msgs = [{"role": "system", "content": core.GSM8K_SYSTEM}, {"role": "user", "content": item["question"]}]
            resp = core.generate_pinned_greedy(mdl, tok, msgs, max_new_tokens=384, seed=42)
            core.append_jsonl_fsync(gsm_gen_path, {"run_fingerprint": run_fp, "model": arm, "task_id": item["task_id"], "messages": msgs, "response": resp})
            pred = core.parse_gsm8k_answer(resp["text"])
            ok = core.gsm8k_match(pred, item["gold"])
            gsm_correct += int(ok)
            core.append_jsonl_fsync(gsm_rec_path, {"run_fingerprint": run_fp, "model": arm, "task_id": item["task_id"], "gold": item["gold"], "pred": pred, "correct": ok, "out_tokens": resp["output_tokens"], "raw": resp["text"]})
        m_res["gsm8k_100"] = {"n": len(gsm_items), "correct": gsm_correct, "acc": round(gsm_correct / len(gsm_items), 4)}
        print(f"  [{arm} gsm8k_100] {m_res['gsm8k_100']}", flush=True)
        eval_summary[arm] = m_res

        del mdl
        gc.collect()
        torch.cuda.empty_cache()

    summary = {"wall_seconds": round(time.monotonic() - t0, 2), "run_fingerprint": run_fp, "adapter_hashes": adapter_hashes, "eval_summary": eval_summary}
    core.atomic_json(out_dir / "summary.json", summary)
    print("[PRIORITY EVAL COMPLETE]", json.dumps(eval_summary, indent=2), flush=True)


if __name__ == "__main__":
    main()
