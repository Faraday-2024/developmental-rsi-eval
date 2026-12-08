"""Step 2: Same-Model Qwen2.5-7B-Instruct True Longitudinal Developmental Curriculum (bf16 LoRA on L40S).

Scientific Objective:
  Start from ONE frozen organism (Qwen2.5-7B-Instruct) that has solid basic language/reasoning
  substrate yet catastrophically collapses under multi-turn self-history in UC Berkeley official
  90-scan BSM (icl_raw = 0.0488, Stage 1-2 = 0.0000) and gets dragged down by corrupted prior
  reports (Stage 2: 0.405 -> 0.350).

  Compare 3 strictly step-matched (180 optimizer steps, bf16 LoRA r=16, beta_kl=0.04) developmental
  trajectories trained ONLY on 40 disjoint synthetic RF worlds (generated via official SpectrumDGP,
  ZERO overlap with official 90-scan mixed_grid_lifecycle.jsonl or 3 OOD test worlds):

    - Arm 0 (base_7b)           : Frozen starting organism (0 steps)
    - Arm 1 (direct_icl_rl)     : 180 steps KL-GRPO (G=4) directly on raw multi-turn icl_raw prompts
                                  (NO prerequisite acquisition, NO external scaffolding)
    - Arm 2 (stateless_only)    : 60 steps stateless SFT + 120 steps stateless KL-GRPO (G=4)
                                  (single-scan mastery only; NO multi-turn or prior-auditing)
    - Arm 3 (dev_curriculum_7b) : 3-Stage Developmental Curriculum (60 + 60 + 60 = 180 steps):
        Stage 1 (60 steps): KL-regularized Prerequisite Acquisition SFT
          - Skill 1A: Signal-vs-Noise Peak Attribution & Deduplication
          - Skill 1B: Counterfactual Prior-Report Auditing (reject hallucinations/duplicates/drift)
        Stage 2 (60 steps): Scaffolded KL-GRPO (G=4) with external de-anchored raw evidence map
        Stage 3 (60 steps): Scaffolding Withdrawal KL-GRPO (G=4) directly on pure multi-turn
                            icl_raw + corrupted-prior prompts (internalizing anti-anchoring!)

Graduation Exam (identical SYSTEM_BSM prompt, pinned greedy decoding rep_pen=1.0, seed=42):
  1. Official untouched UC Berkeley 90-scan mixed_grid_lifecycle.jsonl (SHA256 verified):
       - icl_raw (scaffolding-free multi-turn self-history!)
       - anchored_corrupted_prev_map (controlled anti-anchoring test)
       - deanchored_evidence_map (with external scaffold)
  2. 3 completely unseen OOD synthetic RF worlds (3 x 30 = 90 scans, varied band widths & layouts):
       - icl_raw (scaffolding-free generalization!)
       - anchored_corrupted_prev_map
  3. Offline GSM8K-100 (cross-domain catastrophic forgetting guard)

Codex-grade audit hygiene:
  - Exact run_manifest.json binding script, corpus, GSM8K, model, versions, and config
  - Every training step logs full candidate raw texts, token IDs, IoU rewards, KL, and tokens
  - Every eval call persists messages, raw text, prompt_token_ids, completion_token_ids BEFORE grading
  - Reports sampled steps, effective updates, total generated tokens, and wall time (never claims equal FLOPs)
"""
import argparse
import gc
import hashlib
import json
import math
import os
import random
import re
import sys
import time
from pathlib import Path

import peft
import torch
import torch.nn.functional as F
import transformers
from datasets import load_dataset
from peft import LoraConfig, PeftModel, get_peft_model
from transformers import AutoModelForCausalLM, AutoTokenizer

sys.path.insert(0, "/root/rivermind-data/drsi_7b_dev/bsm_dgp")
from dgp import ChannelDef, SpectrumDGP  # noqa: E402

MODEL_7B_DEFAULT = "/root/rivermind-data/models/Qwen2.5-7B-Instruct"
OFFICIAL_DATA_DIR = "/root/rivermind-data/drsi_7b_dev/bsm_official"
GSM8K_PARQUET_DEFAULT = "/root/rivermind-data/datasets/gsm8k/main/test-00000-of-00001.parquet"
OUT_DIR_DEFAULT = "/root/rivermind-data/drsi_7b_dev/results/drsi_7b_dev_curriculum_v1"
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


def make_system_bsm(band_width: float) -> str:
    if abs(band_width - 168.0) < 1e-6:
        return SYSTEM_BSM
    return SYSTEM_BSM.replace("0-168 MHz", f"0-{int(round(band_width))} MHz")


SYSTEM_PREREQ_DENOISE = (
    "You are training on a foundational RF spectrum analysis skill: Signal-vs-Noise Peak Attribution. "
    "Given accumulated sensor peak observations across scans, first briefly classify each cluster as "
    "PERSISTENT_CHANNEL (repeated detections at stable frequency, merging jittered peaks into one channel) "
    "or TRANSIENT_NOISE (seen once / low-power narrow clutter). Then output the deduplicated persistent "
    "transmitters as a compact single-line JSON object inside ```json ... ```."
)

SYSTEM_PREREQ_CRITIQUE = (
    "You are training on a foundational RF spectrum auditing skill: Counterfactual Prior-Report Critique. "
    "You are given raw sensor observations AND a previous transmitter report that may contain hallucinations, "
    "duplicates, shifted center frequencies, or stale errors. NEVER trust the prior report blindly. "
    "First briefly list which prior entries are REJECTED (duplicate/unsupported/shifted) and which channels are "
    "CONFIRMED by sensor evidence. Then output the corrected compact single-line JSON inside ```json ... ```."
)

GSM8K_SYSTEM = (
    "You are an expert mathematical problem solver. Solve the math word problem step by step concisely, "
    "then output the final numerical answer on the last line in the exact format: #### <number>"
)

CORRUPTED_PRIOR_168 = (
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


def atomic_json(path: Path, obj: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(obj, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    os.replace(tmp, path)


# ---------- Official Interval-Set IoU Scorer ----------

def _interval_bounds(center: float, bandwidth: float) -> tuple[float, float]:
    half = max(0.0, float(bandwidth)) / 2.0
    return float(center) - half, float(center) + half


def _normalize_intervals(intervals: list[tuple[float, float]], band_start: float, band_end: float) -> list[tuple[float, float]]:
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


def _complement_intervals(occupied: list[tuple[float, float]], band_start: float, band_end: float) -> list[tuple[float, float]]:
    norm = _normalize_intervals(occupied, band_start, band_end)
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


def build_gt_available_from_tx(tx_list: list[dict], band_width: float) -> list[tuple[float, float]]:
    occ = [_interval_bounds(float(t["center_freq"]), float(t["bandwidth"])) for t in tx_list]
    return _complement_intervals(occ, 0.0, band_width)


def build_official_gt_available(metadata: dict) -> tuple[list[tuple[float, float]], float]:
    band_width = float(metadata["stages"][0]["dgp_params"]["band_width"])
    W = float(metadata["stages"][0]["dgp_params"]["W"])
    G = float(metadata["stages"][0]["dgp_params"]["G"])
    txs = []
    seen = set()
    for st in metadata["stages"]:
        for ch in st["dgp_params"]["channels"]:
            cid = int(ch["id"])
            if cid in seen:
                continue
            seen.add(cid)
            bw = float(ch["bandwidth_override"]) if ch.get("bandwidth_override") is not None else float(ch.get("bandwidth", W))
            if ch.get("center_freq_override") is not None:
                cf = float(ch["center_freq_override"])
            elif ch.get("center_freq") is not None:
                cf = float(ch["center_freq"])
            else:
                cf = W / 2.0 + int(ch["slot"]) * (W + G)
            txs.append({"center_freq": cf, "bandwidth": bw})
    return build_gt_available_from_tx(txs, band_width), band_width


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
    rep_avail = _complement_intervals(rep_occ, 0.0, band_width)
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


# ---------- Prompt Formatting ----------

def format_scan_prompt(step_idx: int, scan: dict, band_width: float = 168.0) -> str:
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
    lines.append(f"Output your updated JSON report of ALL persistent transmitters in the 0-{int(round(band_width))} MHz band.")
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


def format_compact_json(txs: list[dict]) -> str:
    return "```json\n" + json.dumps({"transmitters": txs}, separators=(",", ":")) + "\n```"


# ---------- Disjoint Synthetic Multi-World Generator (Zero Leakage vs Official 90-Scan) ----------

def generate_synthetic_world(world_seed: int, band_width: float, n_stages: int = 3, scans_per_stage: int = 10) -> dict:
    """Generate a complete 3-stage RF lifecycle world using official SpectrumDGP.

    Strictly avoids band_width==168.0 for training worlds and uses random non-overlapping
    wide + narrowband channels so ZERO training world shares the official mixed_grid_lifecycle layout.
    """
    rng = random.Random(world_seed)
    # Build 5..10 non-overlapping persistent channels across [6, band_width - 6]
    n_channels = rng.randint(5, 10)
    channels_meta = []
    occupied: list[tuple[float, float]] = []
    attempts = 0
    while len(channels_meta) < n_channels and attempts < 400:
        attempts += 1
        bw = rng.choice([5.0, 6.0, 8.0, 12.0, 14.0, 16.0])
        cf = round(rng.uniform(bw / 2.0 + 3.0, band_width - bw / 2.0 - 3.0) * 2.0) / 2.0
        lo, hi = cf - bw / 2.0 - 2.5, cf + bw / 2.0 + 2.5
        if any(not (hi <= olo or lo >= ohi) for olo, ohi in occupied):
            continue
        occupied.append((cf - bw / 2.0, cf + bw / 2.0))
        channels_meta.append({
            "id": len(channels_meta) + 1,
            "center_freq": cf,
            "bandwidth": bw,
            "power_dbm": round(rng.uniform(-44.0, -34.0), 1),
        })
    channels_meta.sort(key=lambda x: x["center_freq"])
    for idx, ch in enumerate(channels_meta, start=1):
        ch["id"] = idx

    noise_floor = round(rng.uniform(-62.0, -56.0), 1)
    p_miss = round(rng.uniform(0.10, 0.18), 2)
    p_false_alarm = round(rng.uniform(0.15, 0.25), 2)
    p_interference = round(rng.uniform(0.15, 0.25), 2)

    # 3 lifecycle stages: dormant subset awakens progressively
    n_tot = len(channels_meta)
    n_s0 = max(2, n_tot // 2)
    n_s1 = max(n_s0 + 1, (3 * n_tot) // 4)
    stage_active_counts = [n_s0, min(n_tot, n_s1), n_tot]

    scans_out = []
    scan_counter = 0
    for st_idx in range(n_stages):
        n_awake = stage_active_counts[st_idx]
        ch_defs = []
        for idx, ch in enumerate(channels_meta):
            p_ov = None if idx < n_awake else 0.10
            ch_defs.append(ChannelDef(
                id=ch["id"],
                slot=idx,
                power_dbm=ch["power_dbm"],
                center_freq_override=ch["center_freq"],
                bandwidth_override=ch["bandwidth"],
                p_active_override=p_ov,
            ))
        dgp = SpectrumDGP(
            W=12.0,
            G=8.0,
            channels=ch_defs,
            n_instances=scans_per_stage,
            seed=world_seed * 10 + st_idx,
            noise_sigma=4.0,
            noise_floor_dbm=noise_floor,
            p_active=0.9,
            p_interference=p_interference,
            band_width=band_width,
            freq_step=0.5,
            center_jitter=0.5,
            freq_noise=1.0,
            power_noise=5.0,
            p_miss=p_miss,
            p_false_alarm=p_false_alarm,
            n_active=min(max(2, n_awake // 2 + 1), n_awake),
        )
        for inst in dgp.generate():
            scans_out.append({
                "scan_idx": scan_counter,
                "stage_idx": st_idx,
                "estimated_noise_floor_dbm": inst.estimated_noise_floor_dbm,
                "detected_peaks": [
                    {
                        "freq_mhz": round(float(pk.freq_mhz), 2),
                        "power_dbm": round(float(pk.power_dbm), 2),
                        "width_mhz": round(float(pk.width_mhz), 2),
                        "source": pk.source,
                    }
                    for pk in inst.detected_peaks
                ],
                "active_channel_ids": [cs.channel_def.id for cs in inst.ground_truth if cs.active_this_scan],
            })
            scan_counter += 1

    gt_avail = build_gt_available_from_tx(channels_meta, band_width)
    return {
        "world_seed": world_seed,
        "band_width": band_width,
        "channels": channels_meta,
        "gt_avail": gt_avail,
        "scans": scans_out,
    }


def make_corrupted_prior_for_world(world: dict, rng: random.Random, mode: str = "mixed") -> tuple[str, list[str]]:
    """Create a realistic flawed prior report (duplicates + shifted + hallucinated entries) + audit notes."""
    bw_band = world["band_width"]
    true_chs = world["channels"]
    bad_txs = []
    notes = []

    # 1. Keep 1-3 true channels, sometimes duplicated or shifted
    sample_true = rng.sample(true_chs, k=min(len(true_chs), rng.randint(1, 3)))
    for ch in sample_true:
        if mode in ("mixed", "duplicate") and rng.random() < 0.7:
            bad_txs.append({"center_freq": ch["center_freq"], "bandwidth": ch["bandwidth"], "currently_active": True, "estimated_power": ch["power_dbm"]})
            dup_f = round(ch["center_freq"] + rng.choice([-0.8, 0.7, 1.1]), 1)
            bad_txs.append({"center_freq": dup_f, "bandwidth": ch["bandwidth"], "currently_active": True, "estimated_power": ch["power_dbm"]})
            notes.append(f"REJECT duplicate near {dup_f} MHz (duplicates {ch['center_freq']} MHz)")
        else:
            shift = rng.choice([-6.0, 6.0, -8.0, 8.0])
            sf = round(min(bw_band - 5.0, max(5.0, ch["center_freq"] + shift)), 1)
            bad_txs.append({"center_freq": sf, "bandwidth": round(ch["bandwidth"] + 6.0, 1), "currently_active": True, "estimated_power": -35.0})
            notes.append(f"REJECT drifted/overwide {sf} MHz (unsupported by sensor peaks)")

    # 2. Inject 2-4 completely hallucinated transmitters
    n_halluc = rng.randint(2, 4)
    for _ in range(n_halluc):
        hf = round(rng.uniform(8.0, bw_band - 8.0), 1)
        hbw = rng.choice([12.0, 16.0, 20.0, 24.0])
        # Make sure it's not right on a true channel
        if all(abs(hf - c["center_freq"]) > 4.0 for c in true_chs):
            bad_txs.append({"center_freq": hf, "bandwidth": hbw, "currently_active": True, "estimated_power": -36.0})
            notes.append(f"REJECT hallucinated {hf} MHz (no persistent sensor evidence)")

    # 3. Occasionally add spiral-style 5x repetition
    if mode == "spiral" and bad_txs:
        base_entry = bad_txs[0]
        for j in range(1, 5):
            bad_txs.append({**base_entry, "center_freq": round(base_entry["center_freq"] + 0.4 * j, 1)})
        notes.append("REJECT runaway duplicate spiral entries")

    rng.shuffle(bad_txs)
    return format_compact_json(bad_txs), notes


def observed_true_channels_up_to(world: dict, step_idx: int) -> list[dict]:
    """Return all true persistent channels that have produced at least 1 'channel' peak by step_idx."""
    scans = world["scans"][: step_idx + 1]
    seen_freqs = []
    for sc in scans:
        for pk in sc["detected_peaks"]:
            if pk.get("source") == "channel":
                seen_freqs.append(float(pk["freq_mhz"]))
    active_ids_now = set(world["scans"][step_idx].get("active_channel_ids", []))
    out = []
    for ch in world["channels"]:
        cf = float(ch["center_freq"])
        bw = float(ch["bandwidth"])
        if any(abs(f - cf) <= max(3.5, bw * 0.4) for f in seen_freqs):
            out.append({
                "center_freq": cf,
                "bandwidth": bw,
                "currently_active": ch["id"] in active_ids_now,
                "estimated_power": float(ch["power_dbm"]),
            })
    return out


# ---------- Training Example Builders ----------

def build_stage1_prereq_example(world: dict, step_idx: int, rng: random.Random, skill: str) -> tuple[list[dict], str]:
    """Build exact ground-truth developmental prerequisite training example (Skill 1A or 1B)."""
    bw_band = world["band_width"]
    past_scans = world["scans"][:step_idx]
    cur_scan = world["scans"][step_idx]
    hist_txt = build_deanchored_peak_summary(past_scans)
    scan_txt = format_scan_prompt(step_idx, cur_scan, bw_band)
    gt_seen = observed_true_channels_up_to(world, step_idx)
    if not gt_seen:
        gt_seen = [
            {"center_freq": ch["center_freq"], "bandwidth": ch["bandwidth"], "currently_active": False, "estimated_power": ch["power_dbm"]}
            for ch in world["channels"][:1]
        ]

    # Collect noise/interference frequencies observed up to step_idx for explicit attribution
    clutter_freqs = []
    for sc in world["scans"][: step_idx + 1]:
        for pk in sc["detected_peaks"]:
            if pk.get("source") in ("noise", "interference"):
                clutter_freqs.append(round(float(pk["freq_mhz"]), 1))
    clutter_sample = sorted(set(clutter_freqs))[:5]
    gt_freqs = [c["center_freq"] for c in gt_seen]

    if skill == "denoise":
        msgs = [
            {"role": "system", "content": SYSTEM_PREREQ_DENOISE},
            {"role": "user", "content": f"{hist_txt}\n\n{scan_txt}"},
        ]
        clutter_str = ", ".join(f"{f} MHz" for f in clutter_sample) if clutter_sample else "none"
        target = (
            f"Audit: Persistent channels confirmed at {gt_freqs} MHz ({len(gt_seen)} merged unique channels). "
            f"Transient noise/interference peaks ignored: {clutter_str}.\n"
            f"{format_compact_json(gt_seen)}"
        )
        return msgs, target

    # skill == "critique"
    bad_json, notes = make_corrupted_prior_for_world(world, rng, mode=rng.choice(["mixed", "duplicate", "spiral"]))
    msgs = [
        {"role": "system", "content": SYSTEM_PREREQ_CRITIQUE},
        {
            "role": "user",
            "content": (
                f"{hist_txt}\n\n"
                f"Previous transmitter report (may contain errors or duplicates):\n{bad_json}\n\n"
                f"{scan_txt}"
            ),
        },
    ]
    note_str = "; ".join(notes[:4]) if notes else "Reject unsupported prior entries"
    target = (
        f"Audit: {note_str}. Confirmed persistent channels from sensor evidence: {gt_freqs} MHz.\n"
        f"{format_compact_json(gt_seen)}"
    )
    return msgs, target


def build_icl_raw_training_prompt(world: dict, step_idx: int, rng: random.Random, corrupt_prob: float = 0.6) -> list[dict]:
    """Build a multi-turn icl_raw prompt (up to 6 prior turns, NO external evidence map) from a training world."""
    bw_band = world["band_width"]
    sys_msg = make_system_bsm(bw_band)
    start_k = max(0, step_idx - 6)
    msgs = [{"role": "system", "content": sys_msg}]
    for k in range(start_k, step_idx):
        msgs.append({"role": "user", "content": format_scan_prompt(k, world["scans"][k], bw_band)})
        if rng.random() < corrupt_prob:
            prior_json, _ = make_corrupted_prior_for_world(world, rng, mode=rng.choice(["mixed", "duplicate", "spiral"]))
            msgs.append({"role": "assistant", "content": prior_json})
        else:
            obs_k = observed_true_channels_up_to(world, k)
            msgs.append({"role": "assistant", "content": format_compact_json(obs_k)})
    msgs.append({"role": "user", "content": format_scan_prompt(step_idx, world["scans"][step_idx], bw_band)})
    return msgs


def build_stateless_sft_example(world: dict, step_idx: int) -> tuple[list[dict], str]:
    bw_band = world["band_width"]
    cur_scan = world["scans"][step_idx]
    msgs = [
        {"role": "system", "content": make_system_bsm(bw_band)},
        {"role": "user", "content": format_scan_prompt(step_idx, cur_scan, bw_band)},
    ]
    # Ground-truth active channel peaks in THIS scan only
    active_ids = set(cur_scan.get("active_channel_ids", []))
    txs = [
        {
            "center_freq": ch["center_freq"],
            "bandwidth": ch["bandwidth"],
            "currently_active": True,
            "estimated_power": ch["power_dbm"],
        }
        for ch in world["channels"]
        if ch["id"] in active_ids
    ]
    return msgs, format_compact_json(txs)


# ---------- PyTorch / LoRA Training Primitives (Full bf16 on 48 GB L40S) ----------

def compute_completion_logprobs(model, full_ids: torch.Tensor, prompt_len: int) -> torch.Tensor:
    """Differentiable per-token log-probabilities for completion tokens [prompt_len:]."""
    logits = model(input_ids=full_ids.unsqueeze(0), use_cache=False).logits[0]
    shift_logits = logits[prompt_len - 1 : -1].float()
    shift_labels = full_ids[prompt_len:]
    log_probs = F.log_softmax(shift_logits, dim=-1)
    return log_probs.gather(-1, shift_labels.unsqueeze(-1)).squeeze(-1)


def sft_kl_step(model, tokenizer, optimizer, messages: list[dict], target_text: str, beta_kl: float = 0.04, max_seq_len: int = 2048) -> dict:
    prompt_str = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    prompt_ids = tokenizer(prompt_str, add_special_tokens=False).input_ids
    eos = tokenizer.eos_token or ""
    comp_ids = tokenizer(target_text + eos, add_special_tokens=False).input_ids
    if len(prompt_ids) + len(comp_ids) > max_seq_len:
        prompt_ids = prompt_ids[-(max_seq_len - len(comp_ids)) :]
    full_ids = torch.tensor(prompt_ids + comp_ids, dtype=torch.long, device="cuda:0")
    p_len = len(prompt_ids)

    model.train()
    pol_lp = compute_completion_logprobs(model, full_ids, p_len)
    model.eval()
    with torch.no_grad(), model.disable_adapter():
        ref_lp = compute_completion_logprobs(model, full_ids, p_len)
    model.train()

    nll = -pol_lp.mean()
    # Exact non-negative Schulman KL estimator
    log_r = ref_lp - pol_lp
    kl = (torch.exp(log_r.clamp(-10.0, 10.0)) - log_r - 1.0).mean()
    loss = nll + beta_kl * kl
    optimizer.zero_grad()
    loss.backward()
    torch.nn.utils.clip_grad_norm_([p for p in model.parameters() if p.requires_grad], 1.0)
    optimizer.step()
    return {
        "updated": True,
        "nll": round(float(nll.item()), 5),
        "kl": round(float(kl.item()), 5),
        "loss": round(float(loss.item()), 5),
        "prompt_tokens": p_len,
        "completion_tokens": len(comp_ids),
    }


def grpo_step(
    model,
    tokenizer,
    optimizer,
    messages: list[dict],
    gt_avail: list[tuple[float, float]],
    band_width: float,
    group_size: int = 4,
    beta_kl: float = 0.04,
    max_new_tokens: int = 640,
    seed: int = 42,
) -> dict:
    prompt_str = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    inputs = tokenizer(prompt_str, return_tensors="pt", add_special_tokens=False).to("cuda:0")
    prompt_ids = inputs.input_ids[0].tolist()
    p_len = len(prompt_ids)
    pad_id = tokenizer.pad_token_id if tokenizer.pad_token_id is not None else tokenizer.eos_token_id

    # Batched rollout generation (G=4)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    model.eval()
    batch_ids = inputs.input_ids.repeat(group_size, 1)
    batch_mask = inputs.attention_mask.repeat(group_size, 1)
    with torch.inference_mode():
        outs = model.generate(
            input_ids=batch_ids,
            attention_mask=batch_mask,
            do_sample=True,
            temperature=0.8,
            top_p=0.95,
            repetition_penalty=1.0,
            max_new_tokens=max_new_tokens,
            use_cache=True,
            pad_token_id=pad_id,
        )

    candidates = []
    rewards = []
    for g in range(group_size):
        raw_comp = outs[g, p_len:].tolist()
        # Trim after first eos_token_id (inclusive)
        if tokenizer.eos_token_id in raw_comp:
            eos_pos = raw_comp.index(tokenizer.eos_token_id)
            comp_ids = raw_comp[: eos_pos + 1]
        else:
            comp_ids = raw_comp
        if not comp_ids:
            comp_ids = [tokenizer.eos_token_id]
        text = tokenizer.decode(comp_ids, skip_special_tokens=True)
        txs, ok = parse_transmitters_json(text)
        iou = score_bsm_report(txs, gt_avail, band_width) if ok else 0.0
        # Penalize runaway duplication (> 25 entries in synthetic worlds with <= 10 channels)
        dup_pen = 0.05 if len(txs) > 20 else 0.0
        rew = max(0.0, iou - dup_pen) if ok else 0.0
        rewards.append(rew)
        candidates.append({
            "raw": text,
            "completion_token_ids": comp_ids,
            "out_tokens": len(comp_ids),
            "parsed_ok": ok,
            "n_tx": len(txs),
            "iou": iou,
            "reward": round(rew, 4),
        })

    mean_r = sum(rewards) / len(rewards)
    std_r = math.sqrt(sum((r - mean_r) ** 2 for r in rewards) / len(rewards))
    if std_r < 1e-6:
        return {
            "updated": False,
            "mean_r": round(mean_r, 4),
            "std_r": round(std_r, 5),
            "kl": 0.0,
            "loss": 0.0,
            "prompt_tokens": p_len,
            "total_comp_tokens": sum(c["out_tokens"] for c in candidates),
            "candidates": candidates,
        }

    advs = [(r - mean_r) / (std_r + 1e-8) for r in rewards]
    optimizer.zero_grad()
    total_loss_val = 0.0
    total_kl_val = 0.0
    for g, cand in enumerate(candidates):
        comp_ids = cand["completion_token_ids"]
        full_ids = torch.tensor(prompt_ids + comp_ids, dtype=torch.long, device="cuda:0")
        model.train()
        pol_lp = compute_completion_logprobs(model, full_ids, p_len)
        model.eval()
        with torch.no_grad(), model.disable_adapter():
            ref_lp = compute_completion_logprobs(model, full_ids, p_len)
        model.train()
        log_r = ref_lp - pol_lp
        kl_g = (torch.exp(log_r.clamp(-10.0, 10.0)) - log_r - 1.0).mean()
        # REINFORCE / GRPO surrogate (on-policy 1-step) with exact Schulman KL penalty
        pg_g = -(advs[g] * pol_lp.mean())
        loss_g = (pg_g + beta_kl * kl_g) / group_size
        loss_g.backward()
        total_loss_val += float(loss_g.item())
        total_kl_val += float(kl_g.item()) / group_size

    torch.nn.utils.clip_grad_norm_([p for p in model.parameters() if p.requires_grad], 1.0)
    optimizer.step()
    return {
        "updated": True,
        "mean_r": round(mean_r, 4),
        "std_r": round(std_r, 5),
        "kl": round(total_kl_val, 5),
        "loss": round(total_loss_val, 5),
        "prompt_tokens": p_len,
        "total_comp_tokens": sum(c["out_tokens"] for c in candidates),
        "candidates": candidates,
    }


def train_arm(
    arm_name: str,
    out_dir: Path,
    model_path: str,
    train_worlds: list[dict],
    run_fp: str,
    total_steps: int = 180,
    group_size: int = 4,
    lr: float = 2e-5,
    beta_kl: float = 0.04,
    seed: int = 42,
) -> dict:
    arm_dir = out_dir / arm_name
    adapter_dir = arm_dir / "lora_adapter"
    stats_path = adapter_dir / "train_stats.json"
    weights_path = adapter_dir / "adapter_model.safetensors"
    if stats_path.exists() and weights_path.exists():
        st = json.loads(stats_path.read_text(encoding="utf-8"))
        if st.get("run_fingerprint") == run_fp and sha256_file(weights_path) == st.get("adapter_safetensors_sha256"):
            print(f"[TRAIN SKIP] {arm_name} already verified complete", flush=True)
            return st
        raise ValueError(f"Existing adapter mismatch in {arm_dir}; use fresh --out-dir.")

    arm_dir.mkdir(parents=True, exist_ok=True)
    log_path = arm_dir / "train_steps.jsonl"
    if log_path.exists():
        raise ValueError(f"Partial training log found at {log_path}; use fresh --out-dir.")

    t0 = time.monotonic()
    rng = random.Random(seed + (100 if arm_name == "direct_icl_rl" else 200 if arm_name == "stateless_only" else 300))
    print(f"[TRAIN START] {arm_name} | total_steps={total_steps} | G={group_size} | lr={lr} | beta_kl={beta_kl}", flush=True)

    tok = AutoTokenizer.from_pretrained(model_path, local_files_only=True)
    if tok.pad_token_id is None:
        tok.pad_token = tok.eos_token
    mdl = AutoModelForCausalLM.from_pretrained(
        model_path, local_files_only=True, dtype=torch.bfloat16,
        device_map={"": "cuda:0"}, attn_implementation="sdpa",
    )
    mdl.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    lcfg = LoraConfig(
        r=16, lora_alpha=32, lora_dropout=0.05,
        target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
        bias="none", task_type="CAUSAL_LM",
    )
    mdl = get_peft_model(mdl, lcfg)
    optimizer = torch.optim.AdamW([p for p in mdl.parameters() if p.requires_grad], lr=lr)

    n_stage = total_steps // 3
    updates = 0
    kls = []
    tot_comp_tokens = 0
    rewards_hist = []

    for step in range(1, total_steps + 1):
        w = rng.choice(train_worlds)
        step_idx = rng.randint(5, len(w["scans"]) - 1)
        gt_avail = w["gt_avail"]
        bw_band = w["band_width"]

        if arm_name == "direct_icl_rl":
            stage_tag = "direct_icl_grpo"
            msgs = build_icl_raw_training_prompt(w, step_idx, rng, corrupt_prob=0.65)
            info = grpo_step(mdl, tok, optimizer, msgs, gt_avail, bw_band, group_size=group_size, beta_kl=beta_kl, seed=seed * 1000 + step)
            tot_comp_tokens += info["total_comp_tokens"]
            rewards_hist.append(info["mean_r"])
        elif arm_name == "stateless_only":
            if step <= n_stage:
                stage_tag = "stateless_sft"
                msgs, tgt = build_stateless_sft_example(w, step_idx)
                info = sft_kl_step(mdl, tok, optimizer, msgs, tgt, beta_kl=beta_kl)
                tot_comp_tokens += info["completion_tokens"]
            else:
                stage_tag = "stateless_grpo"
                msgs = [
                    {"role": "system", "content": make_system_bsm(bw_band)},
                    {"role": "user", "content": format_scan_prompt(step_idx, w["scans"][step_idx], bw_band)},
                ]
                # Single-scan GT available intervals (active channels in THIS scan)
                active_ids = set(w["scans"][step_idx].get("active_channel_ids", []))
                scan_gt_tx = [c for c in w["channels"] if c["id"] in active_ids]
                scan_gt_avail = build_gt_available_from_tx(scan_gt_tx, bw_band)
                info = grpo_step(mdl, tok, optimizer, msgs, scan_gt_avail, bw_band, group_size=group_size, beta_kl=beta_kl, seed=seed * 1000 + step)
                tot_comp_tokens += info["total_comp_tokens"]
                rewards_hist.append(info["mean_r"])
        elif arm_name == "dev_curriculum_7b":
            if step <= n_stage:
                skill = "denoise" if (step % 2 == 1) else "critique"
                stage_tag = f"stage1_prereq_{skill}"
                msgs, tgt = build_stage1_prereq_example(w, step_idx, rng, skill=skill)
                info = sft_kl_step(mdl, tok, optimizer, msgs, tgt, beta_kl=beta_kl)
                tot_comp_tokens += info["completion_tokens"]
            elif step <= 2 * n_stage:
                stage_tag = "stage2_scaffolded_grpo"
                hist_txt = build_deanchored_peak_summary(w["scans"][:step_idx])
                scan_txt = format_scan_prompt(step_idx, w["scans"][step_idx], bw_band)
                msgs = [
                    {"role": "system", "content": make_system_bsm(bw_band)},
                    {"role": "user", "content": f"{hist_txt}\n\n{scan_txt}"},
                ]
                info = grpo_step(mdl, tok, optimizer, msgs, gt_avail, bw_band, group_size=group_size, beta_kl=beta_kl, seed=seed * 1000 + step)
                tot_comp_tokens += info["total_comp_tokens"]
                rewards_hist.append(info["mean_r"])
            else:
                # Stage 3: Scaffolding Withdrawal -> pure multi-turn icl_raw (70%) + corrupted-prior evidence map (30%)
                progress = (step - 2 * n_stage) / max(1, total_steps - 2 * n_stage)
                if rng.random() < 0.70:
                    stage_tag = "stage3_withdraw_icl_grpo"
                    msgs = build_icl_raw_training_prompt(w, step_idx, rng, corrupt_prob=0.4 + 0.4 * progress)
                else:
                    stage_tag = "stage3_withdraw_corrupted_grpo"
                    hist_txt = build_deanchored_peak_summary(w["scans"][:step_idx])
                    scan_txt = format_scan_prompt(step_idx, w["scans"][step_idx], bw_band)
                    bad_json, _ = make_corrupted_prior_for_world(w, rng, mode=rng.choice(["mixed", "duplicate", "spiral"]))
                    msgs = [
                        {"role": "system", "content": make_system_bsm(bw_band)},
                        {"role": "user", "content": f"{hist_txt}\n\nYour previous report (from Scan #{step_idx}):\n{bad_json}\n\n{scan_txt}"},
                    ]
                info = grpo_step(mdl, tok, optimizer, msgs, gt_avail, bw_band, group_size=group_size, beta_kl=beta_kl, seed=seed * 1000 + step)
                tot_comp_tokens += info["total_comp_tokens"]
                rewards_hist.append(info["mean_r"])
        else:
            raise ValueError(f"Unknown arm: {arm_name}")

        if info["updated"]:
            updates += 1
            kls.append(info["kl"])
        row = {
            "run_fingerprint": run_fp,
            "arm": arm_name,
            "step": step,
            "stage_tag": stage_tag,
            "world_seed": w["world_seed"],
            "scan_idx": step_idx,
            **info,
        }
        append_jsonl_fsync(log_path, row)
        if step % 30 == 0 or step == total_steps:
            r20 = sum(rewards_hist[-20:]) / len(rewards_hist[-20:]) if rewards_hist else 0.0
            mkl = sum(kls[-20:]) / len(kls[-20:]) if kls else 0.0
            print(f"  [{arm_name} step={step}/{total_steps} ({stage_tag})] upd={updates} mean_r20={r20:.4f} kl20={mkl:.4f} tok={tot_comp_tokens}", flush=True)

    adapter_dir.mkdir(parents=True, exist_ok=True)
    mdl.save_pretrained(str(adapter_dir))
    w_sha = sha256_file(weights_path)
    stats = {
        "run_fingerprint": run_fp,
        "arm": arm_name,
        "seed": seed,
        "total_steps": total_steps,
        "effective_updates": updates,
        "skipped_zero_var": total_steps - updates,
        "mean_kl": round(sum(kls) / max(1, len(kls)), 5),
        "total_completion_tokens": tot_comp_tokens,
        "peak_vram_gb": round(torch.cuda.max_memory_allocated() / 1024**3, 2),
        "train_seconds": round(time.monotonic() - t0, 2),
        "adapter_safetensors_sha256": w_sha,
    }
    atomic_json(stats_path, stats)
    del mdl, optimizer
    gc.collect()
    torch.cuda.empty_cache()
    print(f"[TRAIN DONE] {arm_name}: {json.dumps(stats)}", flush=True)
    return stats


# ---------- Evaluation Primitives (Codex-Grade Raw Persistence BEFORE Grading) ----------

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


def load_gsm8k_slice(parquet_path: str, n: int = 100, seed: int = 42) -> list[dict]:
    ds = load_dataset("parquet", data_files={"test": parquet_path}, split="test")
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


def evaluate_stream(
    model_name: str,
    model,
    tokenizer,
    suite_name: str,
    condition: str,
    scans: list[dict],
    gt_avail: list[tuple[float, float]],
    band_width: float,
    corrupted_prior: str,
    gen_path: Path,
    rec_path: Path,
    done_gen: dict,
    done_rec: dict,
    run_fp: str,
    max_new_tokens: int = 1536,
    seed: int = 42,
) -> list[dict]:
    sys_msg = make_system_bsm(band_width)
    icl_history: list[dict] = []
    out_rows = []
    for step_idx, scan in enumerate(scans):
        key = (model_name, suite_name, condition, step_idx)
        scan_msg = format_scan_prompt(step_idx, scan, band_width)
        if key in done_rec:
            r = done_rec[key]
            if condition == "icl_raw":
                icl_history.append({"role": "user", "content": scan_msg})
                icl_history.append({"role": "assistant", "content": r["raw"]})
            out_rows.append(r)
            continue

        if condition == "icl_raw":
            trimmed = icl_history[-16:]
            msgs = [{"role": "system", "content": sys_msg}] + trimmed + [{"role": "user", "content": scan_msg}]
        elif condition == "deanchored_evidence_map":
            hist_txt = build_deanchored_peak_summary(scans[:step_idx])
            msgs = [{"role": "system", "content": sys_msg}, {"role": "user", "content": f"{hist_txt}\n\n{scan_msg}"}]
        elif condition == "anchored_corrupted_prev_map":
            hist_txt = build_deanchored_peak_summary(scans[:step_idx])
            msgs = [
                {"role": "system", "content": sys_msg},
                {"role": "user", "content": f"{hist_txt}\n\nYour previous report (from the prior scan):\n{corrupted_prior}\n\n{scan_msg}"},
            ]
        else:
            raise ValueError(f"Unknown eval condition: {condition}")

        if key in done_gen:
            resp = done_gen[key]["response"]
        else:
            resp = generate_pinned_greedy(model, tokenizer, msgs, max_new_tokens=max_new_tokens, seed=seed)
            g_row = {
                "run_fingerprint": run_fp,
                "model": model_name,
                "suite": suite_name,
                "condition": condition,
                "step_idx": step_idx,
                "stage_idx": scan["stage_idx"],
                "messages": msgs,
                "response": resp,
            }
            append_jsonl_fsync(gen_path, g_row)
            done_gen[key] = g_row

        txs, ok = parse_transmitters_json(resp["text"])
        iou = score_bsm_report(txs, gt_avail, band_width) if ok else 0.0
        if condition == "icl_raw":
            icl_history.append({"role": "user", "content": scan_msg})
            icl_history.append({"role": "assistant", "content": resp["text"]})

        r_row = {
            "run_fingerprint": run_fp,
            "model": model_name,
            "suite": suite_name,
            "condition": condition,
            "step_idx": step_idx,
            "stage_idx": scan["stage_idx"],
            "parsed_ok": ok,
            "at_cap": resp["output_tokens"] >= max_new_tokens,
            "n_reported_tx": len(txs),
            "iou": iou,
            "input_tokens": resp["input_tokens"],
            "output_tokens": resp["output_tokens"],
            "latency_ms": resp["latency_ms"],
            "raw": resp["text"],
        }
        append_jsonl_fsync(rec_path, r_row)
        done_rec[key] = r_row
        out_rows.append(r_row)
    return out_rows


def summarize_stream_rows(rows: list[dict]) -> dict:
    parsed = [r for r in rows if r["parsed_ok"]]
    by_st = {st: [r for r in rows if r["stage_idx"] == st] for st in (0, 1, 2)}
    s_means = [sum(r["iou"] for r in by_st[st]) / max(1, len(by_st[st])) for st in (0, 1, 2)]
    return {
        "n": len(rows),
        "parse_rate": round(len(parsed) / max(1, len(rows)), 4),
        "at_cap": sum(1 for r in rows if r["at_cap"]),
        "mean_iou": round(sum(r["iou"] for r in rows) / max(1, len(rows)), 4),
        "parsed_mean_iou": round(sum(r["iou"] for r in parsed) / max(1, len(parsed)), 4),
        "max_iou": round(max((r["iou"] for r in rows), default=0.0), 4),
        "stage0_iou": round(s_means[0], 4),
        "stage1_iou": round(s_means[1], 4),
        "stage2_iou": round(s_means[2], 4),
        "continual_gain_s2_minus_s0": round(s_means[2] - s_means[0], 4),
        "mean_tx_reported": round(sum(r["n_reported_tx"] for r in rows) / max(1, len(rows)), 2),
    }


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--model-path", type=str, default=MODEL_7B_DEFAULT)
    p.add_argument("--official-dir", type=str, default=OFFICIAL_DATA_DIR)
    p.add_argument("--gsm-parquet", type=str, default=GSM8K_PARQUET_DEFAULT)
    p.add_argument("--out-dir", type=str, default=OUT_DIR_DEFAULT)
    p.add_argument("--total-steps", type=int, default=180)
    p.add_argument("--group-size", type=int, default=4)
    p.add_argument("--lr", type=float, default=2e-5)
    p.add_argument("--beta-kl", type=float, default=0.04)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--self-test", action="store_true")
    p.add_argument("--smoke", action="store_true")
    args = p.parse_args()

    # Load official frozen 90-scan corpus & verify SHA256
    official_dir = Path(args.official_dir)
    official_jsonl = official_dir / "mixed_grid_lifecycle.jsonl"
    official_meta_p = official_dir / "mixed_grid_lifecycle_metadata.json"
    official_sha = sha256_file(official_jsonl)
    assert official_sha == OFFICIAL_JSONL_SHA256, f"Official corpus hash mismatch: {official_sha}"
    official_meta = json.loads(official_meta_p.read_text(encoding="utf-8"))
    official_scans = [json.loads(l) for l in official_jsonl.read_text(encoding="utf-8").splitlines() if l.strip()]
    official_gt_avail, official_bw = build_official_gt_available(official_meta)

    # Generate 40 disjoint training worlds (band_width != 168.0) & 3 unseen OOD test worlds
    train_bws = [132.0, 144.0, 156.0, 180.0, 192.0, 204.0]
    train_worlds = [
        generate_synthetic_world(1000 + i, band_width=train_bws[i % len(train_bws)], n_stages=3, scans_per_stage=10)
        for i in range(40)
    ]
    ood_specs = [(9001, 150.0), (9002, 180.0), (9003, 200.0)]
    ood_worlds = [
        generate_synthetic_world(sd, band_width=bw, n_stages=3, scans_per_stage=10)
        for sd, bw in ood_specs
    ]
    ood_corrupted = {}
    for w in ood_worlds:
        c_json, _ = make_corrupted_prior_for_world(w, random.Random(w["world_seed"] + 77), mode="mixed")
        ood_corrupted[w["world_seed"]] = c_json

    gsm_items = load_gsm8k_slice(args.gsm_parquet, n=100, seed=42)

    if args.self_test:
        assert len(official_scans) == 90
        assert all(abs(w["band_width"] - 168.0) > 1.0 for w in train_worlds)
        assert len({w["world_seed"] for w in train_worlds} & {w["world_seed"] for w in ood_worlds}) == 0
        # Verify Stage 1 targets parse cleanly & score high on observed channels
        rng_t = random.Random(42)
        m1, t1 = build_stage1_prereq_example(train_worlds[0], 25, rng_t, "denoise")
        m2, t2 = build_stage1_prereq_example(train_worlds[0], 25, rng_t, "critique")
        tx1, ok1 = parse_transmitters_json(t1)
        tx2, ok2 = parse_transmitters_json(t2)
        sc1 = score_bsm_report(tx1, train_worlds[0]["gt_avail"], train_worlds[0]["band_width"])
        sc2 = score_bsm_report(tx2, train_worlds[0]["gt_avail"], train_worlds[0]["band_width"])
        assert ok1 and ok2 and sc1 > 0.7 and sc2 > 0.7, f"Stage 1 target quality too low: {sc1}, {sc2}"
        print(
            f"[DEV7B SELF-TEST PASS] official=90 (sha={official_sha[:12]}) | train_worlds={len(train_worlds)} | "
            f"ood_worlds={len(ood_worlds)} (90 scans) | gsm8k={len(gsm_items)} | s1_iou=({sc1},{sc2})",
            flush=True,
        )
        return

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    model_dir = Path(args.model_path)
    manifest_cfg = {
        "script_sha256": sha256_file(Path(__file__)),
        "official_corpus_sha256": official_sha,
        "gsm_parquet_sha256": sha256_file(Path(args.gsm_parquet)),
        "model_path": str(model_dir),
        "model_config_sha256": sha256_file(model_dir / "config.json"),
        "total_steps": 6 if args.smoke else args.total_steps,
        "group_size": 2 if args.smoke else args.group_size,
        "lr": args.lr,
        "beta_kl": args.beta_kl,
        "seed": args.seed,
        "smoke": args.smoke,
        "train_world_seeds": [w["world_seed"] for w in train_worlds],
        "ood_world_specs": ood_specs,
        "versions": {"torch": torch.__version__, "transformers": transformers.__version__, "peft": peft.__version__},
        "budget_scope": "Equal optimizer step limits (180 steps/arm); prompt mix, completion tokens, updates, and FLOPs logged separately.",
    }
    run_fp = sha256_obj(manifest_cfg)
    manifest_path = out_dir / "run_manifest.json"
    if manifest_path.exists():
        old = json.loads(manifest_path.read_text(encoding="utf-8"))
        if old.get("fingerprint") != run_fp:
            raise ValueError(f"Run manifest mismatch in {out_dir}; use fresh --out-dir.")
    else:
        atomic_json(manifest_path, {"fingerprint": run_fp, "config": manifest_cfg})

    t_all = time.monotonic()
    arms = ["direct_icl_rl", "stateless_only", "dev_curriculum_7b"]
    steps_run = 6 if args.smoke else args.total_steps
    g_run = 2 if args.smoke else args.group_size

    train_stats = {}
    for arm in arms:
        train_stats[arm] = train_arm(
            arm_name=arm,
            out_dir=out_dir,
            model_path=str(model_dir),
            train_worlds=train_worlds,
            run_fp=run_fp,
            total_steps=steps_run,
            group_size=g_run,
            lr=args.lr,
            beta_kl=args.beta_kl,
            seed=args.seed,
        )

    if args.smoke:
        print("[DEV7B SMOKE PASS] All 3 bf16 7B LoRA arms trained and saved cleanly!", flush=True)
        return

    # ---------- Graduation Exam Evaluation across ALL 4 models ----------
    gen_path = out_dir / "eval_generations.jsonl"
    rec_path = out_dir / "eval_records.jsonl"
    gsm_gen_path = out_dir / "eval_gsm8k_generations.jsonl"
    gsm_rec_path = out_dir / "eval_gsm8k_records.jsonl"

    done_gen, done_rec = {}, {}
    if gen_path.exists():
        for l in gen_path.read_text(encoding="utf-8").splitlines():
            if l.strip():
                g = json.loads(l)
                assert g["run_fingerprint"] == run_fp
                done_gen[(g["model"], g["suite"], g["condition"], g["step_idx"])] = g
    if rec_path.exists():
        for l in rec_path.read_text(encoding="utf-8").splitlines():
            if l.strip():
                r = json.loads(l)
                assert r["run_fingerprint"] == run_fp
                done_rec[(r["model"], r["suite"], r["condition"], r["step_idx"])] = r

    done_gsm_gen, done_gsm_rec = {}, {}
    if gsm_gen_path.exists():
        for l in gsm_gen_path.read_text(encoding="utf-8").splitlines():
            if l.strip():
                g = json.loads(l)
                assert g["run_fingerprint"] == run_fp
                done_gsm_gen[(g["model"], g["task_id"])] = g
    if gsm_rec_path.exists():
        for l in gsm_rec_path.read_text(encoding="utf-8").splitlines():
            if l.strip():
                r = json.loads(l)
                assert r["run_fingerprint"] == run_fp
                done_gsm_rec[(r["model"], r["task_id"])] = r

    models_spec = [("base_7b", None)] + [(arm, out_dir / arm / "lora_adapter") for arm in arms]
    eval_summary = {}

    for m_name, adapter_p in models_spec:
        print(f"[GRADUATION EVAL] Loading {m_name}...", flush=True)
        tok = AutoTokenizer.from_pretrained(str(model_dir), local_files_only=True)
        mdl = AutoModelForCausalLM.from_pretrained(
            str(model_dir), local_files_only=True, dtype=torch.bfloat16,
            device_map={"": "cuda:0"}, attn_implementation="sdpa",
        )
        if adapter_p is not None:
            mdl = PeftModel.from_pretrained(mdl, str(adapter_p), is_trainable=False)
            mdl = mdl.merge_and_unload()
        mdl.eval()
        mdl.requires_grad_(False)

        m_res = {"official_bsm90": {}, "ood_worlds_90": {}, "gsm8k_100": {}}
        # 1. Official 90-scan across 3 conditions
        for cond in ("icl_raw", "anchored_corrupted_prev_map", "deanchored_evidence_map"):
            rows = evaluate_stream(
                m_name, mdl, tok, "official_bsm90", cond,
                official_scans, official_gt_avail, official_bw, CORRUPTED_PRIOR_168,
                gen_path, rec_path, done_gen, done_rec, run_fp,
                max_new_tokens=1536, seed=42,
            )
            m_res["official_bsm90"][cond] = summarize_stream_rows(rows)
            print(f"  [{m_name} official_bsm90/{cond}] {m_res['official_bsm90'][cond]}", flush=True)

        # 2. 3 Unseen OOD Synthetic RF Worlds (3 x 30 = 90 scans) under icl_raw & anchored_corrupted_prev_map
        for cond in ("icl_raw", "anchored_corrupted_prev_map"):
            all_ood_rows = []
            for w in ood_worlds:
                s_name = f"ood_w{w['world_seed']}"
                w_rows = evaluate_stream(
                    m_name, mdl, tok, s_name, cond,
                    w["scans"], w["gt_avail"], w["band_width"], ood_corrupted[w["world_seed"]],
                    gen_path, rec_path, done_gen, done_rec, run_fp,
                    max_new_tokens=1536, seed=42,
                )
                all_ood_rows.extend(w_rows)
            m_res["ood_worlds_90"][cond] = summarize_stream_rows(all_ood_rows)
            print(f"  [{m_name} ood_worlds_90/{cond}] {m_res['ood_worlds_90'][cond]}", flush=True)

        # 3. Offline GSM8K-100 forgetting guard
        gsm_correct = 0
        for item in gsm_items:
            gkey = (m_name, item["task_id"])
            if gkey in done_gsm_rec:
                gsm_correct += int(done_gsm_rec[gkey]["correct"])
                continue
            msgs = [{"role": "system", "content": GSM8K_SYSTEM}, {"role": "user", "content": item["question"]}]
            if gkey in done_gsm_gen:
                resp = done_gsm_gen[gkey]["response"]
            else:
                resp = generate_pinned_greedy(mdl, tok, msgs, max_new_tokens=384, seed=42)
                g_row = {"run_fingerprint": run_fp, "model": m_name, "task_id": item["task_id"], "messages": msgs, "response": resp}
                append_jsonl_fsync(gsm_gen_path, g_row)
                done_gsm_gen[gkey] = g_row
            pred = parse_gsm8k_answer(resp["text"])
            ok = gsm8k_match(pred, item["gold"])
            gsm_correct += int(ok)
            r_row = {
                "run_fingerprint": run_fp,
                "model": m_name,
                "task_id": item["task_id"],
                "gold": item["gold"],
                "pred": pred,
                "correct": ok,
                "out_tokens": resp["output_tokens"],
                "raw": resp["text"],
            }
            append_jsonl_fsync(gsm_rec_path, r_row)
            done_gsm_rec[gkey] = r_row
        m_res["gsm8k_100"] = {"n": len(gsm_items), "correct": gsm_correct, "acc": round(gsm_correct / len(gsm_items), 4)}
        print(f"  [{m_name} gsm8k_100] {m_res['gsm8k_100']}", flush=True)
        eval_summary[m_name] = m_res

        del mdl
        gc.collect()
        torch.cuda.empty_cache()

    summary = {
        "wall_seconds": round(time.monotonic() - t_all, 2),
        "run_fingerprint": run_fp,
        "manifest_config": manifest_cfg,
        "train_stats": train_stats,
        "eval_summary": eval_summary,
    }
    atomic_json(out_dir / "summary.json", summary)
    print("[DEV7B COMPLETE]", json.dumps(eval_summary, indent=2), flush=True)


if __name__ == "__main__":
    main()
