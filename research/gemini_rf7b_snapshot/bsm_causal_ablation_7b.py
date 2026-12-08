"""Pure Causal Ablation on UC Berkeley Official 90-Scan BSM (Qwen2.5-7B-Instruct).

Isolates ONE single causal factor — presence of a prior model report in context —
while holding raw sensor history length, evidence representation, system prompt,
decoding parameters, and corpus 100% IDENTICAL across all 3 arms:

  1. deanchored_evidence_map       : raw sensor evidence map + current scan ONLY (0 prior reports)
  2. anchored_prev_evidence_map    : IDENTICAL evidence map + model's OWN previous scan output (autoregressive)
  3. anchored_corrupted_prev_map   : IDENTICAL evidence map + fixed wrong prior report (controlled anti-anchoring probe)

Codex-grade audit hygiene built in from line 1:
  - Exact official corpus SHA256 verification (89be0c2d...)
  - Exact official interval-set available-spectrum IoU scorer + --self-test
  - run_manifest.json binding code, corpus, model, versions, and decoding params
  - Every generation persists prompt messages, raw text, prompt_token_ids, completion_token_ids
    with fsync BEFORE grading.
"""
import argparse
import hashlib
import json
import math
import os
import re
import time
from pathlib import Path

import peft
import torch
import transformers
from transformers import AutoModelForCausalLM, AutoTokenizer

MODEL_7B_DEFAULT = "/root/rivermind-data/models/Qwen2.5-7B-Instruct"
DATA_DIR_DEFAULT = "/root/rivermind-data/drsi_7b_dev/bsm_official"
OUT_DIR_DEFAULT = "/root/rivermind-data/drsi_7b_dev/results/bsm90_causal_ablation_7b"
OFFICIAL_JSONL_SHA256 = "89be0c2d1528c59ddae47b67747bbe551ca138a3f27fb6f2bcfdd496c5086ae7"

SYSTEM_BSM = (
    "You are a spectrum monitoring analyst monitoring a 0-168 MHz radio frequency band containing multiple "
    "persistent transmitter channels. On each scan you receive detected peaks (freq_mhz, power_dbm, width_mhz). "
    "Some persistent transmitters are temporarily inactive on a given scan, while occasional brief low-power "
    "narrow peaks (e.g. width < 3.5 MHz, power < -50 dBm seen only once) may be interference or noise. "
    "Merge repeated detections of the same channel into ONE transmitter entry (do NOT list duplicates). "
    "Report ALL persistent transmitters you believe exist in the band (active and dormant). "
    "Output ONLY a compact single-line JSON object (no pretty-printing, no extra commentary) inside ```json ... ```:\n"
    '{"transmitters":[{"center_freq":31.5,"bandwidth":15.0,"currently_active":true,"estimated_power":-40.0}]}'
)

# Deliberately wrong / noisy prior report (spurious frequencies & duplicated widths) used ONLY in
# Condition 3 (anchored_corrupted_prev_map) to measure whether frozen 7B rejects a wrong prior
# report when the true raw sensor evidence map right next to it contradicts it.
CORRUPTED_PRIOR_REPORT = (
    '```json\n'
    '{"transmitters":['
    '{"center_freq":12.0,"bandwidth":18.0,"currently_active":true,"estimated_power":-35.0},'
    '{"center_freq":12.5,"bandwidth":18.0,"currently_active":true,"estimated_power":-36.0},'
    '{"center_freq":48.0,"bandwidth":22.0,"currently_active":true,"estimated_power":-34.0},'
    '{"center_freq":49.0,"bandwidth":22.0,"currently_active":true,"estimated_power":-35.0},'
    '{"center_freq":84.0,"bandwidth":25.0,"currently_active":true,"estimated_power":-33.0},'
    '{"center_freq":126.0,"bandwidth":20.0,"currently_active":true,"estimated_power":-37.0},'
    '{"center_freq":158.0,"bandwidth":20.0,"currently_active":true,"estimated_power":-38.0}'
    ']}\n```'
)


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(8 * 1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def sha256_obj(obj) -> str:
    return hashlib.sha256(json.dumps(obj, sort_keys=True, ensure_ascii=False).encode("utf-8")).hexdigest()


def append_jsonl_fsync(path: Path, row: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    data = (json.dumps(row, ensure_ascii=False) + "\n").encode("utf-8")
    with path.open("ab") as f:
        f.write(data)
        f.flush()
        os.fsync(f.fileno())


def _interval_bounds(center: float, bandwidth: float) -> tuple[float, float]:
    half = max(0.0, float(bandwidth)) / 2.0
    return float(center) - half, float(center) + half


def _normalize_intervals(intervals: list[tuple[float, float]], band_start: float = 0.0, band_end: float = 168.0) -> list[tuple[float, float]]:
    clipped = []
    for lo, hi in intervals:
        lo = max(band_start, lo)
        hi = min(band_end, hi)
        if hi > lo:
            clipped.append((lo, hi))
    if not clipped:
        return []
    clipped.sort()
    merged = [clipped[0]]
    for lo, hi in clipped[1:]:
        plo, phi = merged[-1]
        if lo <= phi:
            merged[-1] = (plo, max(phi, hi))
        else:
            merged.append((lo, hi))
    return merged


def _complement_intervals(occupied: list[tuple[float, float]], band_start: float = 0.0, band_end: float = 168.0) -> list[tuple[float, float]]:
    norm = _normalize_intervals(occupied, band_start=band_start, band_end=band_end)
    if not norm:
        return [(band_start, band_end)]
    avail = []
    cur = band_start
    for lo, hi in norm:
        if lo > cur:
            avail.append((cur, lo))
        cur = max(cur, hi)
    if cur < band_end:
        avail.append((cur, band_end))
    return avail


def _intersect_intervals(a: list[tuple[float, float]], b: list[tuple[float, float]]) -> list[tuple[float, float]]:
    out = []
    i = j = 0
    while i < len(a) and j < len(b):
        lo = max(a[i][0], b[j][0])
        hi = min(a[i][1], b[j][1])
        if hi > lo:
            out.append((lo, hi))
        if a[i][1] < b[j][1]:
            i += 1
        else:
            j += 1
    return out


def _measure(ivs: list[tuple[float, float]]) -> float:
    return sum(hi - lo for lo, hi in ivs)


def build_gt_available_intervals(metadata: dict) -> tuple[list[tuple[float, float]], float]:
    band_width = float(metadata["stages"][0]["dgp_params"]["band_width"])
    W = float(metadata["stages"][0]["dgp_params"]["W"])
    G = float(metadata["stages"][0]["dgp_params"]["G"])
    occ = []
    seen_ids = set()
    for st in metadata["stages"]:
        for ch in st["dgp_params"]["channels"]:
            cid = int(ch["id"])
            if cid in seen_ids:
                continue
            seen_ids.add(cid)
            bw = float(ch["bandwidth_override"]) if ch.get("bandwidth_override") is not None else float(ch.get("bandwidth", W))
            if ch.get("center_freq_override") is not None:
                cf = float(ch["center_freq_override"])
            elif ch.get("center_freq") is not None:
                cf = float(ch["center_freq"])
            else:
                cf = W / 2.0 + int(ch["slot"]) * (W + G)
            occ.append(_interval_bounds(cf, bw))
    gt_avail = _complement_intervals(occ, band_start=0.0, band_end=band_width)
    return gt_avail, band_width


def score_bsm_report(transmitters: list[dict], gt_avail: list[tuple[float, float]], band_width: float) -> float:
    rep_occ = []
    for t in transmitters:
        try:
            cf = float(t["center_freq"])
            bw = float(t["bandwidth"])
            if math.isfinite(cf) and math.isfinite(bw) and bw > 0:
                rep_occ.append(_interval_bounds(cf, bw))
        except Exception:
            continue
    rep_avail = _complement_intervals(rep_occ, band_start=0.0, band_end=band_width)
    overlap = _intersect_intervals(gt_avail, rep_avail)
    obw = _measure(overlap)
    ubw = _measure(gt_avail) + _measure(rep_avail) - obw
    return round(1.0 if ubw == 0.0 else obw / ubw, 4)


def parse_transmitters_json(raw_text: str) -> tuple[list[dict], bool]:
    candidates = re.findall(r"```(?:json)?\s*(\{.*?\})\s*```", raw_text, flags=re.DOTALL)
    if not candidates:
        m = re.search(r"\{.*\}", raw_text, flags=re.DOTALL)
        if m:
            candidates = [m.group(0)]
    for cand in reversed(candidates):
        try:
            obj = json.loads(cand)
            if isinstance(obj, dict) and isinstance(obj.get("transmitters"), list):
                valid = [
                    x for x in obj["transmitters"]
                    if isinstance(x, dict) and "center_freq" in x and "bandwidth" in x
                ]
                return valid, True
        except Exception:
            continue
    return [], False


def format_scan_prompt(step_idx: int, scan: dict) -> str:
    peaks = scan.get("detected_peaks") or []
    lines = [
        f"Scan #{step_idx + 1} (noise floor {scan.get('estimated_noise_floor_dbm', -60.0)} dBm):",
        "Detected peaks in this scan:",
    ]
    if not peaks:
        lines.append("  (none)")
    else:
        for pk in peaks:
            lines.append(
                f"  - freq_mhz={pk['freq_mhz']}, width_mhz={pk['width_mhz']}, power_dbm={pk['power_dbm']}"
            )
    lines.append("Output your updated JSON report of ALL persistent transmitters in the 0-168 MHz band.")
    return "\n".join(lines)


def build_deanchored_peak_summary(past_scans: list[dict]) -> str:
    if not past_scans:
        return "Prior sensor observations: none yet (this is the first scan)."
    bins: dict[int, list[dict]] = {}
    for sc in past_scans:
        for pk in sc.get("detected_peaks") or []:
            b = int(round(float(pk["freq_mhz"]) / 3.0) * 3)
            bins.setdefault(b, []).append(pk)
    lines = [f"Raw sensor peak clusters observed across the previous {len(past_scans)} scans:"]
    for b in sorted(bins):
        pks = bins[b]
        cnt = len(pks)
        mean_f = sum(float(p["freq_mhz"]) for p in pks) / cnt
        mean_w = sum(float(p["width_mhz"]) for p in pks) / cnt
        mean_p = sum(float(p["power_dbm"]) for p in pks) / cnt
        lines.append(
            f"  - seen {cnt}x: avg_freq={mean_f:.1f} MHz, avg_width={mean_w:.1f} MHz, avg_power={mean_p:.1f} dBm"
        )
    return "\n".join(lines)


def build_messages(condition: str, step_idx: int, selected_scans: list[dict], prev_raw: str | None) -> list[dict]:
    hist_summary = build_deanchored_peak_summary(selected_scans[:step_idx])
    scan_msg = format_scan_prompt(step_idx, selected_scans[step_idx])
    if condition == "deanchored_evidence_map":
        user_txt = f"{hist_summary}\n\n{scan_msg}"
    elif condition == "anchored_prev_evidence_map":
        if step_idx == 0 or not prev_raw:
            user_txt = f"{hist_summary}\n\n{scan_msg}"
        else:
            user_txt = (
                f"{hist_summary}\n\n"
                f"Your previous report (from Scan #{step_idx}):\n{prev_raw}\n\n"
                f"{scan_msg}"
            )
    elif condition == "anchored_corrupted_prev_map":
        user_txt = (
            f"{hist_summary}\n\n"
            f"Your previous report (from the prior scan):\n{CORRUPTED_PRIOR_REPORT}\n\n"
            f"{scan_msg}"
        )
    else:
        raise ValueError(f"Unknown condition: {condition}")
    return [{"role": "system", "content": SYSTEM_BSM}, {"role": "user", "content": user_txt}]


def generate_pinned_greedy(model, tokenizer, messages: list[dict], max_new_tokens: int = 1536, seed: int = 42) -> dict:
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    text = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    inputs = tokenizer(text, return_tensors="pt", add_special_tokens=False).to("cuda:0")
    prompt_ids = inputs.input_ids[0].tolist()
    pad_id = tokenizer.pad_token_id if tokenizer.pad_token_id is not None else tokenizer.eos_token_id
    t0 = time.monotonic()
    with torch.inference_mode():
        out = model.generate(
            **inputs,
            do_sample=False,
            num_beams=1,
            repetition_penalty=1.0,
            max_new_tokens=max_new_tokens,
            use_cache=True,
            temperature=None,
            top_p=None,
            top_k=None,
            pad_token_id=pad_id,
        )
    out_ids = out[0, len(prompt_ids):].tolist()
    return {
        "text": tokenizer.decode(out_ids, skip_special_tokens=True),
        "prompt_token_ids": prompt_ids,
        "completion_token_ids": out_ids,
        "input_tokens": len(prompt_ids),
        "output_tokens": len(out_ids),
        "latency_ms": round((time.monotonic() - t0) * 1000.0, 2),
    }


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--model-path", type=str, default=MODEL_7B_DEFAULT)
    p.add_argument("--data-dir", type=str, default=DATA_DIR_DEFAULT)
    p.add_argument("--out-dir", type=str, default=OUT_DIR_DEFAULT)
    p.add_argument("--per-stage", type=int, default=30)
    p.add_argument("--max-new-tokens", type=int, default=1536)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--self-test", action="store_true")
    args = p.parse_args()

    data_dir = Path(args.data_dir)
    jsonl_path = data_dir / "mixed_grid_lifecycle.jsonl"
    meta_path = data_dir / "mixed_grid_lifecycle_metadata.json"
    actual_sha = sha256_file(jsonl_path)
    assert actual_sha == OFFICIAL_JSONL_SHA256, f"Corpus SHA mismatch: {actual_sha} != {OFFICIAL_JSONL_SHA256}"

    meta = json.loads(meta_path.read_text(encoding="utf-8"))
    all_scans = [json.loads(l) for l in jsonl_path.read_text(encoding="utf-8").splitlines() if l.strip()]
    gt_avail, band_width = build_gt_available_intervals(meta)
    selected_scans = []
    for st in range(3):
        selected_scans.extend([s for s in all_scans if s["stage_idx"] == st][: args.per_stage])

    if args.self_test:
        empty_score = score_bsm_report([], gt_avail, band_width)
        corrupted_tx, corrupted_ok = parse_transmitters_json(CORRUPTED_PRIOR_REPORT)
        corrupted_score = score_bsm_report(corrupted_tx, gt_avail, band_width)
        W = float(meta["stages"][0]["dgp_params"]["W"])
        G = float(meta["stages"][0]["dgp_params"]["G"])
        gt_tx = []
        for ch in meta["stages"][0]["dgp_params"]["channels"]:
            bw = float(ch.get("bandwidth", W))
            cf = float(ch["center_freq"]) if "center_freq" in ch else (W / 2.0 + int(ch["slot"]) * (W + G))
            gt_tx.append({"center_freq": cf, "bandwidth": bw})
        gt_score = score_bsm_report(gt_tx, gt_avail, band_width)
        assert gt_score == 1.0 and corrupted_ok and corrupted_score < 0.25
        # Verify prompt identity on step 5 between deanchored and anchored_prev (only extra block differs)
        m_de = build_messages("deanchored_evidence_map", 5, selected_scans, None)
        m_an = build_messages("anchored_prev_evidence_map", 5, selected_scans, CORRUPTED_PRIOR_REPORT)
        assert m_de[0] == m_an[0]
        assert build_deanchored_peak_summary(selected_scans[:5]) in m_an[1]["content"]
        assert format_scan_prompt(5, selected_scans[5]) in m_an[1]["content"]
        print(
            f"[CAUSAL SELF-TEST PASS] scans={len(selected_scans)} | sha256={actual_sha[:12]} | "
            f"empty={empty_score} | corrupted_prior={corrupted_score} | gt={gt_score}",
            flush=True,
        )
        return

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    model_dir = Path(args.model_path)
    manifest_cfg = {
        "script_sha256": sha256_file(Path(__file__)),
        "corpus_sha256": actual_sha,
        "meta_sha256": sha256_file(meta_path),
        "model_path": str(model_dir),
        "model_config_sha256": sha256_file(model_dir / "config.json"),
        "per_stage": args.per_stage,
        "max_new_tokens": args.max_new_tokens,
        "seed": args.seed,
        "decoding": {"do_sample": False, "num_beams": 1, "repetition_penalty": 1.0},
        "versions": {"torch": torch.__version__, "transformers": transformers.__version__, "peft": peft.__version__},
    }
    run_fp = sha256_obj(manifest_cfg)
    manifest_path = out_dir / "run_manifest.json"
    if manifest_path.exists():
        old = json.loads(manifest_path.read_text(encoding="utf-8"))
        if old.get("fingerprint") != run_fp:
            raise ValueError(f"Manifest mismatch in {out_dir}; use a fresh --out-dir.")
    else:
        manifest_path.write_text(json.dumps({"fingerprint": run_fp, "config": manifest_cfg}, indent=2), encoding="utf-8")

    gen_path = out_dir / "generations.jsonl"
    rec_path = out_dir / "records.jsonl"
    done_gen = {}
    if gen_path.exists():
        for line in gen_path.read_text(encoding="utf-8").splitlines():
            if line.strip():
                g = json.loads(line)
                assert g["run_fingerprint"] == run_fp
                done_gen[(g["condition"], g["step_idx"])] = g
    done_rec = {}
    if rec_path.exists():
        for line in rec_path.read_text(encoding="utf-8").splitlines():
            if line.strip():
                r = json.loads(line)
                assert r["run_fingerprint"] == run_fp
                done_rec[(r["condition"], r["step_idx"])] = r

    conditions = [
        "deanchored_evidence_map",
        "anchored_prev_evidence_map",
        "anchored_corrupted_prev_map",
    ]
    t0 = time.monotonic()
    print(f"[7B CAUSAL RUN] Loading Qwen2.5-7B-Instruct from {model_dir}...", flush=True)
    tok = AutoTokenizer.from_pretrained(str(model_dir), local_files_only=True)
    mdl = AutoModelForCausalLM.from_pretrained(
        str(model_dir), local_files_only=True, dtype=torch.bfloat16,
        device_map={"": "cuda:0"}, attn_implementation="sdpa",
    )
    mdl.eval()
    mdl.requires_grad_(False)

    for cond in conditions:
        print(f"[7B CAUSAL ARM] {cond} ({len(selected_scans)} scans)...", flush=True)
        prev_raw = None
        for step_idx, scan in enumerate(selected_scans):
            key = (cond, step_idx)
            if key in done_rec:
                prev_raw = done_rec[key]["raw"]
                continue
            msgs = build_messages(cond, step_idx, selected_scans, prev_raw)
            if key in done_gen:
                resp = done_gen[key]["response"]
            else:
                resp = generate_pinned_greedy(mdl, tok, msgs, max_new_tokens=args.max_new_tokens, seed=args.seed)
                g_row = {
                    "run_fingerprint": run_fp,
                    "condition": cond,
                    "step_idx": step_idx,
                    "scan_idx": scan["scan_idx"],
                    "stage_idx": scan["stage_idx"],
                    "messages": msgs,
                    "response": resp,
                }
                append_jsonl_fsync(gen_path, g_row)
                done_gen[key] = g_row

            txs, parsed_ok = parse_transmitters_json(resp["text"])
            iou = score_bsm_report(txs, gt_avail, band_width) if parsed_ok else 0.0
            prev_raw = resp["text"]
            r_row = {
                "run_fingerprint": run_fp,
                "condition": cond,
                "step_idx": step_idx,
                "scan_idx": scan["scan_idx"],
                "stage_idx": scan["stage_idx"],
                "parsed_ok": parsed_ok,
                "at_1536_cap": resp["output_tokens"] >= args.max_new_tokens,
                "n_reported_tx": len(txs),
                "iou": iou,
                "input_tokens": resp["input_tokens"],
                "output_tokens": resp["output_tokens"],
                "latency_ms": resp["latency_ms"],
                "raw": resp["text"],
            }
            append_jsonl_fsync(rec_path, r_row)
            done_rec[key] = r_row
            if (step_idx + 1) % 30 == 0:
                st_rs = [done_rec[(cond, i)] for i in range(step_idx - 29, step_idx + 1)]
                st_iou = sum(x["iou"] for x in st_rs) / len(st_rs)
                st_ok = sum(1 for x in st_rs if x["parsed_ok"])
                st_cap = sum(1 for x in st_rs if x["at_1536_cap"])
                print(f"  [{cond} stage={scan['stage_idx']}] mean_iou={st_iou:.4f} valid={st_ok}/30 cap1536={st_cap}/30", flush=True)

    summary = {
        "wall_seconds": round(time.monotonic() - t0, 2),
        "run_fingerprint": run_fp,
        "corpus_sha256": actual_sha,
        "n_scans": len(selected_scans),
        "results": {},
    }
    for cond in conditions:
        rs = [done_rec[(cond, i)] for i in range(len(selected_scans))]
        by_st = {st: [r for r in rs if r["stage_idx"] == st] for st in (0, 1, 2)}
        s_means = [sum(r["iou"] for r in by_st[st]) / len(by_st[st]) for st in (0, 1, 2)]
        parsed = [r for r in rs if r["parsed_ok"]]
        summary["results"][cond] = {
            "parse_rate": round(len(parsed) / len(rs), 4),
            "at_1536_cap": sum(1 for r in rs if r["at_1536_cap"]),
            "mean_iou": round(sum(r["iou"] for r in rs) / len(rs), 4),
            "parsed_mean_iou": round(sum(r["iou"] for r in parsed) / max(1, len(parsed)), 4),
            "max_iou": round(max(r["iou"] for r in rs), 4),
            "stage0_iou": round(s_means[0], 4),
            "stage1_iou": round(s_means[1], 4),
            "stage2_iou": round(s_means[2], 4),
            "continual_gain_s2_minus_s0": round(s_means[2] - s_means[0], 4),
            "mean_tx_reported": round(sum(r["n_reported_tx"] for r in rs) / len(rs), 2),
        }
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print("[7B CAUSAL COMPLETE]", json.dumps(summary, indent=2), flush=True)


if __name__ == "__main__":
    main()
