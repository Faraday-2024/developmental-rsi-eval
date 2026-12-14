"""Balanced Aspect-Ratio-True MuJoCo Counterfactual Collision Pool Generator.

Requires the external rsi_physvlm simulation and geometry packages.

Generates strictly balanced 4-way factual x counterfactual classes (25% chance baseline):
  A: Hits blue target in BOTH original and blocker-removed scenes
  B: Hits blue target ONLY in original scene (green blocker deflects red ball INTO blue target!)
  C: Hits blue target ONLY if green blocker is removed (green blocker SHIELDS blue target!)
  D: Misses blue target in BOTH scenes (50% hits blocker & deflects away; 50% misses blocker & misses target)

Every scene renders 6 lossless prefix RGB frames at aspect-ratio-true 320x200 (200 px/m, exact circles)
and asserts zero counterfactual divergence inside the observation prefix.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from collections import Counter
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

from rsi_physvlm.data import BOUNDS, COLORS, RADII  # noqa: E402
from rsi_physvlm.simulation import _run_branch  # noqa: E402


def render_prefix_true_aspect(states: np.ndarray, width: int = 320, height: int = 200) -> np.ndarray:
    """Calibrated top-view RGB rendering with true 1.6:1.0 physical aspect ratio (exact circles)."""
    assert abs((width / BOUNDS[0]) - (height / BOUNDS[1])) < 1e-6, "Must preserve 1.6:1.0 aspect ratio"
    scale = width / BOUNDS[0]
    frames = []
    for state in states:
        image = Image.new("RGB", (width, height), (28, 31, 36))
        draw = ImageDraw.Draw(image)
        draw.rectangle((1, 1, width - 2, height - 2), outline=(60, 66, 76), width=1)
        for (x, y, _, _), radius, color in zip(state, RADII, COLORS, strict=True):
            r_px = radius * scale
            px = x * scale
            py = y * scale
            draw.ellipse((px - r_px, py - r_px, px + r_px, py + r_px), fill=color)
        frames.append(np.asarray(image, dtype=np.uint8))
    return np.stack(frames, axis=0)


def sample_candidate_scene(rng: np.random.Generator, target_class: str):
    """Propose physical initial configuration likely to fall into target_class, then verify strictly via MuJoCo."""
    lane = float(rng.uniform(0.30, 0.70))
    bx = float(rng.uniform(0.11, 0.17))
    kx = float(rng.uniform(0.48, 0.62))
    tx = float(rng.uniform(0.84, 1.06))
    speed = float(rng.uniform(0.75, 1.08))
    direction = int(rng.choice((-1, 1)))

    if target_class == "A":
        k_off = direction * float(rng.uniform(0.13, 0.22))
        t_off = int(rng.choice((-1, 1))) * float(rng.uniform(0.0, 0.080))
    elif target_class == "B":
        k_off = direction * float(rng.uniform(0.042, 0.098))
        t_off = (-direction) * float(rng.uniform(0.105, 0.26))
    elif target_class == "C":
        k_off = direction * float(rng.uniform(0.0, 0.085))
        t_off = int(rng.choice((-1, 1))) * float(rng.uniform(0.0, 0.080))
    elif target_class == "D_blk":
        k_off = direction * float(rng.uniform(0.0, 0.085))
        t_off = direction * float(rng.uniform(0.115, 0.24))
    else:  # D_clean
        k_off = direction * float(rng.uniform(0.13, 0.22))
        t_off = int(rng.choice((-1, 1))) * float(rng.uniform(0.115, 0.24))

    ky = float(np.clip(lane + k_off, 0.09, 0.91))
    ty = float(np.clip(lane + t_off, 0.09, 0.91))
    centers = ((bx, lane), (kx, ky), (tx, ty))
    return centers, speed


def classify_outcome(fact_hit: bool, rem_hit: bool) -> str:
    if fact_hit and rem_hit:
        return "A"
    if fact_hit and not rem_hit:
        return "B"
    if (not fact_hit) and rem_hit:
        return "C"
    return "D"


def generate_balanced_pool(
    out_npz: Path,
    per_class: int,
    seed: int,
    prefix: int = 6,
    horizon: int = 28,
    dt: float = 0.04,
    width: int = 320,
    height: int = 200,
) -> dict:
    import mujoco

    rng = np.random.default_rng(seed)
    quotas = {
        "A": per_class,
        "B": per_class,
        "C": per_class,
        "D_blk": per_class // 2,
        "D_clean": per_class - (per_class // 2),
    }
    buckets: dict[str, list[dict]] = {k: [] for k in quotas}
    attempts = 0
    max_attempts = per_class * 800

    for target_key, need in quotas.items():
        want_cls = "D" if target_key.startswith("D_") else target_key
        while len(buckets[target_key]) < need:
            attempts += 1
            if attempts > max_attempts:
                raise RuntimeError(f"Exceeded attempt budget ({max_attempts}) while filling {target_key} ({len(buckets[target_key])}/{need})")
            centers, speed = sample_candidate_scene(rng, target_key)
            ok_sep = True
            for i in range(3):
                for j in range(i + 1, 3):
                    dist = np.hypot(centers[i][0] - centers[j][0], centers[i][1] - centers[j][1])
                    if dist < (RADII[i] + RADII[j] + 0.04):
                        ok_sep = False
                        break
            if not ok_sep:
                continue

            factual, contact_f = _run_branch(mujoco, centers, speed, None, prefix - 1 + horizon, dt)
            altered, contact_a = _run_branch(mujoco, centers, speed, 1, prefix - 1 + horizon, dt)
            if not np.allclose(factual[:prefix, [0, 2]], altered[:prefix, [0, 2]], atol=1e-6):
                continue
            if contact_f[: prefix - 1].any() or contact_a[: prefix - 1].any():
                continue

            fact_hit = bool(contact_f[prefix - 1 :, 0, 2].any())
            rem_hit = bool(contact_a[prefix - 1 :, 0, 2].any())
            blk_hit = bool(contact_f[prefix - 1 :, 0, 1].any())
            cls = classify_outcome(fact_hit, rem_hit)
            if cls != want_cls:
                continue
            if target_key == "D_blk" and not blk_hit:
                continue
            if target_key == "D_clean" and blk_hit:
                continue

            hit_steps_a = np.where(contact_a[prefix - 1 :, 0, 2])[0]
            rem_time = float((int(hit_steps_a[0]) + 1) * dt) if len(hit_steps_a) > 0 else -1.0
            delta_x = float(altered[-1, 0, 0] - factual[-1, 0, 0])
            video = render_prefix_true_aspect(factual[:prefix], width=width, height=height)
            buckets[target_key].append({
                "video": video,
                "answer": cls,
                "subtype": target_key,
                "hits_blocker": blk_hit,
                "factual_hit": fact_hit,
                "removal_hit": rem_hit,
                "removal_contact_time_s": round(rem_time, 4),
                "delta_displacement_m": round(delta_x, 4),
                "centers": np.asarray(centers, dtype=np.float32),
                "speed": float(speed),
            })

    d_merged = []
    for i in range(max(len(buckets["D_blk"]), len(buckets["D_clean"]))):
        if i < len(buckets["D_blk"]):
            d_merged.append(buckets["D_blk"][i])
        if i < len(buckets["D_clean"]):
            d_merged.append(buckets["D_clean"][i])
    all_rows = []
    for i in range(per_class):
        for seq in (buckets["A"], buckets["B"], buckets["C"], d_merged):
            all_rows.append(seq[i])

    out_npz.parent.mkdir(parents=True, exist_ok=True)
    videos = np.stack([r["video"] for r in all_rows], axis=0)
    meta_rows = []
    for idx, r in enumerate(all_rows):
        meta_rows.append({
            "idx": idx,
            "uid": f"simphys_s{seed}_{idx:04d}",
            "answer": r["answer"],
            "subtype": r["subtype"],
            "hits_blocker": r["hits_blocker"],
            "factual_hit": r["factual_hit"],
            "removal_hit": r["removal_hit"],
            "removal_contact_time_s": r["removal_contact_time_s"],
            "delta_displacement_m": r["delta_displacement_m"],
            "centers": r["centers"].tolist(),
            "speed": round(r["speed"], 4),
        })

    np.savez_compressed(out_npz, videos=videos)
    meta_p = out_npz.with_suffix(".meta.json")
    summary = {
        "seed": seed,
        "total": len(meta_rows),
        "per_class": per_class,
        "video_shape": list(videos.shape),
        "class_counts": dict(Counter(r["answer"] for r in meta_rows)),
        "subtype_counts": dict(Counter(r["subtype"] for r in meta_rows)),
        "hits_blocker_count": sum(r["hits_blocker"] for r in meta_rows),
        "factual_hit_count": sum(r["factual_hit"] for r in meta_rows),
        "removal_hit_count": sum(r["removal_hit"] for r in meta_rows),
        "attempts": attempts,
        "npz_sha256": hashlib.sha256(out_npz.read_bytes()).hexdigest(),
        "items": meta_rows,
    }
    meta_p.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(
        f"[SIMPHYS GEN DONE] {out_npz.name} | n={len(meta_rows)} shape={videos.shape} "
        f"classes={summary['class_counts']} subtypes={summary['subtype_counts']} "
        f"blk={summary['hits_blocker_count']} attempts={attempts}",
        flush=True,
    )
    return summary


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--out-npz", type=str, required=True)
    p.add_argument("--per-class", type=int, default=30)
    p.add_argument("--seed", type=int, default=90001)
    args = p.parse_args()
    generate_balanced_pool(Path(args.out_npz), per_class=args.per_class, seed=args.seed)


if __name__ == "__main__":
    main()
